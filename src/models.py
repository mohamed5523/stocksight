import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf

from config import (ADF_ALPHA, INTERVAL_LEVEL, LJUNG_BOX_LAG, MIN_MONTHS_MODEL, MIN_MONTHS_SEASONAL_NAIVE, SARIMA_MAX_PQ,
                    SEASON, SEASONAL_STRENGTH_MIN)
from grouping import seasonal_strength

# (d, D) options from the simplest; the seasonal difference is tried first when the training data has a yearly pattern
SEASONAL_FIRST = [(0, 1), (1, 1), (0, 0), (1, 0)]
PLAIN_FIRST = [(0, 0), (1, 0), (0, 1), (1, 1)]


def history_rule(history, method):
    """Which method can really run on this history: the short-history rule."""
    months = len(history)
    if months == 0:
        return None
    if method == 'naive' or months < MIN_MONTHS_SEASONAL_NAIVE:
        return 'naive'
    if method == 'seasonal_naive' or months < MIN_MONTHS_MODEL:
        return 'seasonal_naive'
    return method


def naive(history, months):
    return pd.Series(history.iloc[-1], index=months, dtype=float)


def seasonal_naive(history, months):
    return pd.Series([history.loc[month - pd.DateOffset(months=SEASON)] for month in months], index=months, dtype=float)


def not_converged(notes):
    return {note['fit'] for note in notes if note['warning'].startswith('ConvergenceWarning')}


def fit_quietly(fit_function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = fit_function()
    return result, [f'{w.category.__name__}: {w.message}' for w in caught]


def holt_winters(history, months, seasonal=None):
    # multiplicative seasonality needs every month above zero, so series with zero months get additive only
    options = [seasonal] if seasonal else ['add'] + (['mul'] if (history > 0).all() else [])
    fits, notes = {}, []
    for option in options:
        model = ExponentialSmoothing(history, trend='add', damped_trend=True, seasonal=option,
                                     seasonal_periods=SEASON, initialization_method='estimated')
        fits[option], caught = fit_quietly(model.fit)
        notes += [{'fit': f'seasonal={option}', 'warning': message} for message in caught]
    # a fit whose optimiser did not converge is not used; a forced option (the add/mul comparison) is kept as it is
    usable = list(fits) if seasonal else [o for o in fits if f'seasonal={o}' not in not_converged(notes)]
    info = {f'aicc_{option}': fits[option].aicc for option in fits}
    info['not_converged'] = ' '.join(sorted(not_converged(notes)))
    if not usable:
        return None, info, [{**note, 'chosen': False} for note in notes]
    chosen = min(usable, key=lambda option: fits[option].aicc)
    notes = [{**note, 'chosen': note['fit'] == f'seasonal={chosen}'} for note in notes]
    forecast = pd.Series(fits[chosen].forecast(len(months)).to_numpy(), index=months).clip(lower=0)
    return forecast, {'seasonal': chosen, **info}, notes


def adf_pvalue(values):
    return float(adfuller(values.dropna(), autolag='AIC', result_object=True).pvalue)


def difference(values, d, D):
    out = values.copy()
    if D:
        out = out.diff(SEASON)
    if d:
        out = out.diff()
    return out.dropna()


def choose_differencing(history):
    strength = seasonal_strength(history)
    order = SEASONAL_FIRST if strength >= SEASONAL_STRENGTH_MIN else PLAIN_FIRST
    pvalues = {(d, D): adf_pvalue(difference(history, d, D)) for d, D in order}
    # the first option whose ADF test rejects a unit root at 5%
    chosen = next((option for option in order if pvalues[option] < ADF_ALPHA), (1, 1))
    return chosen, pvalues, strength


def shortlist_orders(stationary):
    n = len(stationary)
    nlags = min(SEASON, n // 2 - 1)
    bound = 1.96 / np.sqrt(n)
    acf_values, pacf_values = acf(stationary, nlags=nlags), pacf(stationary, nlags=nlags)
    significant = lambda values, lag: lag <= nlags and abs(values[lag]) > bound
    p_max = max([lag for lag in range(1, SARIMA_MAX_PQ + 1) if significant(pacf_values, lag)], default=0)
    q_max = max([lag for lag in range(1, SARIMA_MAX_PQ + 1) if significant(acf_values, lag)], default=0)
    # lag 12 cannot be read when the differenced series is too short; then both 0 and 1 stay in the shortlist
    P_max = int(significant(pacf_values, SEASON)) if nlags >= SEASON else 1
    Q_max = int(significant(acf_values, SEASON)) if nlags >= SEASON else 1
    return list(itertools.product(range(p_max + 1), range(q_max + 1), range(P_max + 1), range(Q_max + 1)))


def select_sarima(history):
    (d, D), pvalues, strength = choose_differencing(history)
    shortlist = shortlist_orders(difference(history, d, D))
    results, notes = [], []
    for p, q, P, Q in shortlist:
        model = SARIMAX(history, order=(p, d, q), seasonal_order=(P, D, Q, SEASON))
        fit, caught = fit_quietly(lambda: model.fit(disp=False))
        notes += [{'fit': f'{(p, d, q)}x{(P, D, Q, SEASON)}', 'warning': message} for message in caught]
        results.append((fit.aic, (p, d, q), (P, D, Q, SEASON), fit))
    usable = [row for row in results if f'{row[1]}x{row[2]}' not in not_converged(notes)]
    if not usable:
        return None, {'d': d, 'D': D, 'not_converged': len(results)}, [{**note, 'chosen': False} for note in notes]
    aic, order, seasonal_order, fit = min(usable, key=lambda row: row[0])
    notes = [{**note, 'chosen': note['fit'] == f'{order}x{seasonal_order}'} for note in notes]
    resid = fit.resid.iloc[d + SEASON * D:]
    lb_lag = min(LJUNG_BOX_LAG, len(resid) // 2)
    lb_p = float(acorr_ljungbox(resid, lags=[lb_lag], return_df=True)['lb_pvalue'].iloc[0])
    info = {'seasonal_strength': strength, 'd': d, 'D': D,
            **{f'adf_p_d{a}_D{b}': value for (a, b), value in sorted(pvalues.items())},
            'shortlist': ' '.join(f'({p},{q})({P},{Q})' for p, q, P, Q in shortlist), 'order': str(order),
            'seasonal_order': str(seasonal_order), 'aic': aic, 'ljung_box_lag': lb_lag, 'ljung_box_p': lb_p,
            'residuals_white_noise': lb_p > 0.05, 'not_converged': len(results) - len(usable)}
    return fit, info, notes


def sarima(history, months):
    fit, info, notes = select_sarima(history)
    if fit is None:
        return None, None, None, info, notes
    # statsmodels alpha is the share outside the interval, so 1 - 0.80 = 0.2 gives the 80% interval
    frame = fit.get_forecast(steps=len(months)).summary_frame(alpha=1 - INTERVAL_LEVEL)
    forecast = pd.Series(frame['mean'].to_numpy(), index=months).clip(lower=0)
    lower = pd.Series(frame['mean_ci_lower'].to_numpy(), index=months).clip(lower=0)
    upper = pd.Series(frame['mean_ci_upper'].to_numpy(), index=months).clip(lower=0)
    return forecast, lower, upper, info, notes
