import numpy as np
import pandas as pd

from config import INTERVAL_LEVEL

LOW_Q, HIGH_Q = (1 - INTERVAL_LEVEL) / 2, 1 - (1 - INTERVAL_LEVEL) / 2
POOLING = {'all': ['used_method'], 'horizon': ['used_method', 'h'], 'group': ['used_method', 'group']}


def add_scaled_residual(forecasts):
    # residual = actual - forecast, so the interval is forecast + quantile * scale
    out = forecasts.copy()
    out['scaled_residual'] = (out['actual'] - out['forecast']) / out['scale']
    return out


def residual_quantiles(errors, pooling):
    keys = POOLING[pooling]
    table = errors.groupby(keys)['scaled_residual'].quantile([LOW_Q, HIGH_Q]).unstack()
    table.columns = ['q_low', 'q_high']
    table['n_errors'] = errors.groupby(keys).size()
    fallback = errors.groupby('used_method')['scaled_residual'].quantile([LOW_Q, HIGH_Q]).unstack()
    fallback.columns = ['q_low', 'q_high']
    return table, fallback


def apply_intervals(forecasts, errors, pooling):
    """Empirical bounds from pooled scaled residuals; a cell with no errors uses the method-wide pool."""
    table, fallback = residual_quantiles(errors, pooling)
    keys = POOLING[pooling]
    out = forecasts.copy()
    cells = table.reindex(pd.MultiIndex.from_frame(out[keys]) if len(keys) > 1 else out[keys[0]])
    method_wide = fallback.reindex(out['used_method'])
    q_low = np.where(cells['q_low'].notna(), cells['q_low'], method_wide['q_low'])
    q_high = np.where(cells['q_high'].notna(), cells['q_high'], method_wide['q_high'])
    out['lower'] = (out['forecast'] + q_low * out['scale']).clip(lower=0)
    out['upper'] = (out['forecast'] + q_high * out['scale']).clip(lower=0)
    out['upper'] = np.maximum(out['upper'], out['lower'])
    return out


def known_before_origin(forecasts, errors, pooling):
    """Intervals for each window use only errors whose month is before that window's first month."""
    parts = []
    for _, part in forecasts.groupby('fold', sort=False):
        origin = part['month'].min()
        parts.append(apply_intervals(part, errors[errors['month'] < origin], pooling))
    return pd.concat(parts)


def own_errors(forecasts):
    """Residuals of each method's own forecasts; a fallback row belongs to the method it fell back to."""
    own = forecasts[(forecasts['method'] == forecasts['used_method']) & forecasts['actual'].notna()]
    return add_scaled_residual(own)
