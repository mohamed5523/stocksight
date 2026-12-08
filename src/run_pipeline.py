import math
import platform
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm
import sklearn
import statsmodels
from sklearn.preprocessing import StandardScaler
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

import data_prep
from folds import make_folds
import features as feat
import grouping
import intervals
import make_report
import models
from config import (CHAMPION_MARGIN, DAILY_FILE, DEV_END, FIGURES, FUTURE, GROUP_MIN_ARI, HOLDOUT, HORIZON,
                    INTERVAL_LEVEL, ITEMS, LIMITED_GROUP, MIN_MONTHS_MODEL, MIN_SARIMA_SERIES, N_FOLDS, OUTPUTS,
                    METHOD_NAMES, REPORT, SIMPLICITY)
from metrics import coverage, scores

UNIT_COLUMNS = {'mae', 'bias', 'smape', 'mape', 'mean_width', 'forecast', 'lower', 'upper', 'lower_80', 'upper_80', 'by_hand',
                'pipeline', 'mean_monthly_units', 'aic', 'aicc_add', 'aicc_mul'}

start = time.time()
for folder in (OUTPUTS, FIGURES, REPORT):
    folder.mkdir(exist_ok=True)
pd.set_option('display.width', 150)
pd.set_option('display.max_columns', 20)
versions = {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
            'statsmodels': statsmodels.__version__, 'scikit-learn': sklearn.__version__,
            'lightgbm': lightgbm.__version__, 'matplotlib': matplotlib.__version__}
print('Versions:', versions)
assert DAILY_FILE.exists(), 'Run python src/generate_data.py first'


def save_csv(frame, name, index=False):
    """Values in units keep 2 decimals, ratios, shares and p-values 3, so the report can quote the files exactly."""
    out = frame.copy()
    for column in out.columns:
        if pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].round(2 if column in UNIT_COLUMNS else 3)
    out.to_csv(OUTPUTS / name, index=index, date_format='%Y-%m-%d')

# 1. Monthly table and completeness check
print('\n=== 1. Monthly table ===')
daily = data_prep.load_daily()
check = data_prep.completeness_check(daily)
monthly = data_prep.monthly_table(daily, check)
assert monthly.shape == (60, 30)
long = data_prep.to_long(monthly)
check.to_csv(OUTPUTS / 'completeness_check.csv', index=False)
monthly.to_csv(OUTPUTS / 'monthly_sales.csv')
print(f'Daily rows {len(daily):,} -> monthly table {monthly.shape[0]} months x {monthly.shape[1]} series')
print('Incomplete months:', check.groupby('status').agg(months=('month', 'size'), series=('series', 'nunique')).to_dict())
print(check[check['status'] == 'days missing'].to_string(index=False))

# 2. Folds, written before any model is fitted
print('\n=== 2. Folds ===')
dev_months = monthly.index[monthly.index <= DEV_END]
fold_table = make_folds(dev_months)
folds = fold_table.to_dict('records')
fold_table.to_csv(OUTPUTS / 'fold_dates.csv', index=False, date_format='%Y-%m')
print(fold_table.to_string(index=False))
print(f'Holdout {HOLDOUT.min():%Y-%m} to {HOLDOUT.max():%Y-%m}, future {FUTURE.min():%Y-%m} to {FUTURE.max():%Y-%m}')

# 3. Series groups, fitted on the first fold's training months only
print('\n=== 3. Series groups ===')
group_fit_end = fold_table.loc[0, 'train_end']
group_features = grouping.series_features(monthly.loc[:group_fit_end])
X_groups = StandardScaler().fit_transform(group_features[grouping.FEATURES])
k_table = grouping.evaluate_k(X_groups)
stable = k_table[(k_table['seed_ari_mean'] >= GROUP_MIN_ARI) & (k_table['subsample_ari_mean'] >= GROUP_MIN_ARI)]
k_chosen = int(stable['silhouette'].idxmax())
labels, centre_distance, _ = grouping.fit_groups(group_features, k_chosen)
profiles = grouping.profile_groups(group_features, labels)
group_names = profiles['name'].to_dict()
series_group = {sid: group_names[g] for sid, g in labels.items()}
for sid in monthly.columns.difference(labels.index):
    series_group[sid] = LIMITED_GROUP
print(k_table.round(3).to_string())
print(f'Chosen k = {k_chosen} (highest silhouette among k with mean seed and subsample ARI >= {GROUP_MIN_ARI})')
print(profiles.round(3).to_string())
per_group = math.ceil(MIN_SARIMA_SERIES / k_chosen)
sarima_series = sorted(centre_distance.groupby(labels).nsmallest(per_group).index.get_level_values(1))
assert len(sarima_series) >= MIN_SARIMA_SERIES and {series_group[s] for s in sarima_series} == set(group_names.values())
print('SARIMA series (closest to each group centre):', sarima_series)
save_csv(k_table, 'group_k_selection.csv', index=True)
save_csv(profiles, 'group_profiles.csv', index=True)
save_csv(group_features.assign(group=labels, group_name=labels.map(group_names)), 'series_groups.csv', index=True)
summary_lines = ['# Series grouping summary', '',
                 f'Fitted on {group_fit_end:%B %Y} and earlier (the training months of the first fold), so no later '
                 'month shapes the groups. Features per series, scaled with StandardScaler: '
                 f"{', '.join(grouping.FEATURES)}. The {len(monthly.columns) - len(labels)} iced coffee series had no sales "
                 f'by then and form the rule-based group "{LIMITED_GROUP}".', '',
                 f'**Chosen k = {k_chosen}**: the highest silhouette among the k values whose mean seed ARI and mean '
                 f'subsample ARI are both at least {GROUP_MIN_ARI}.', '', '| k | silhouette | seed ARI mean | seed ARI min | '
                 'subsample ARI mean | subsample ARI min | smallest group |', '|---|---|---|---|---|---|---|']
summary_lines += [f'| {k} | {r.silhouette:.3f} | {r.seed_ari_mean:.3f} | {r.seed_ari_min:.3f} | {r.subsample_ari_mean:.3f} | '
                  f'{r.subsample_ari_min:.3f} | {int(r.smallest_group)} |' for k, r in k_table.iterrows()]
summary_lines += ['', 'Each profile value is the median over the series of the group.', '',
                  '| Group | Series | Mean units per month | Variability (CV) | Share of zero months | '
                  'Seasonal strength | Members |', '|---|---|---|---|---|---|---|']
summary_lines += [f'| {r["name"]} | {int(r.series)} | {r.mean_monthly_units:,.1f} | {r.cv:.2f} | {r.zero_share:.2f} | '
                  f'{r.seasonal_strength:.2f} | {r.members} |' for _, r in profiles.iterrows()]
summary_lines += [f'| {LIMITED_GROUP} | {len(monthly.columns) - len(labels)} | no sales before '
                  f'{pd.Timestamp(ITEMS["I6"]["launch"]):%B %Y} | - | - | - | '
                  f'{", ".join(sorted(monthly.columns.difference(labels.index)))} |']
(OUTPUTS / 'grouping_summary.md').write_text('\n'.join(summary_lines) + '\n', encoding='utf-8')


# 4. Backtest of the baselines, Holt-Winters and SARIMA
fit_notes = []


def history_of(sid, train_end):
    return monthly.loc[:train_end, sid].dropna()


def base_row(period, fold, method, sid, months, history, actual):
    return pd.DataFrame({'period': period, 'fold': fold, 'method': method, 'series': sid, 'store': sid[:2],
                         'item': sid[3:], 'group': series_group[sid], 'month': months, 'h': range(1, len(months) + 1),
                         'actual': actual.to_numpy(), 'history_months': len(history),
                         'limited_history': len(history) < MIN_MONTHS_MODEL,
                         'scale': max(history.iloc[-12:].mean(), 1) if len(history) else np.nan})


def classical_forecast(method, history, months, sid, fold):
    used = models.history_rule(history, method)
    lower = upper = None
    info = {}
    if used is None:
        return None, None, None, None, info
    if used == 'naive':
        forecast = models.naive(history, months)
    elif used == 'seasonal_naive':
        forecast = models.seasonal_naive(history, months)
    elif used == 'holt_winters':
        forecast, info, notes = models.holt_winters(history, months)
        fit_notes.extend({'method': method, 'fold': fold, 'series': sid, **n} for n in notes)
    else:
        forecast, lower, upper, info, notes = models.sarima(history, months)
        fit_notes.extend({'method': method, 'fold': fold, 'series': sid, **n} for n in notes)
    if forecast is None:
        # no fit converged: the window is scored with seasonal naive and counted as a fallback
        used, forecast = 'seasonal_naive', models.seasonal_naive(history, months)
    return forecast, lower, upper, used, info


def run_classical(period, fold, train_end, months, methods):
    assert train_end < months.min(), 'history must end before the forecast window starts'
    rows, details = [], []
    for sid in monthly.columns:
        history = history_of(sid, train_end)
        actual = monthly[sid].reindex(months)
        for method in methods:
            if method == 'sarima' and sid not in sarima_series:
                continue
            frame = base_row(period, fold, method, sid, months, history, actual)
            forecast, lower, upper, used, info = classical_forecast(method, history, months, sid, fold)
            frame['used_method'] = used
            frame['forecast'] = forecast.to_numpy() if forecast is not None else np.nan
            frame['model_lower'] = lower.to_numpy() if lower is not None else np.nan
            frame['model_upper'] = upper.to_numpy() if upper is not None else np.nan
            rows.append(frame)
            if info:
                details.append({'period': period, 'fold': fold, 'method': method, 'series': sid, **info})
    return pd.concat(rows, ignore_index=True), details


print('\n=== 4. Backtest: baselines, Holt-Winters, SARIMA ===')
classical, model_details, hw_variants = [], [], []
for f in folds:
    months = pd.date_range(f['test_start'], f['test_end'], freq='MS')
    frame, details = run_classical('backtest', f['fold'], f['train_end'], months,
                                   ['naive', 'seasonal_naive', 'holt_winters', 'sarima'])
    classical.append(frame)
    model_details += details
    for sid in monthly.columns:
        history = history_of(sid, f['train_end'])
        if len(history) < MIN_MONTHS_MODEL:
            continue
        actual = monthly[sid].reindex(months)
        for option in ['add', 'mul']:
            if option == 'mul' and (history <= 0).any():
                continue
            forecast, _, notes = models.holt_winters(history, months, seasonal=option)
            fit_notes.extend({'method': f'holt_winters {option} only (comparison)', 'fold': f['fold'], 'series': sid,
                              **n} for n in notes)
            hw_variants.append({'fold': f['fold'], 'series': sid, 'seasonal': option,
                                'mae': np.mean(np.abs(forecast - actual))})
backtest = pd.concat(classical, ignore_index=True)
details_table = pd.DataFrame(model_details)
hw_choice = details_table[details_table['method'] == 'holt_winters']['seasonal'].value_counts()
print('Holt-Winters seasonal type chosen by AICc:', hw_choice.to_dict())
sarima_details = details_table[details_table['method'] == 'sarima']
print(sarima_details[['fold', 'series', 'd', 'D', 'order', 'seasonal_order', 'aic', 'ljung_box_p']].round(3).to_string(
    index=False))

# 5. LightGBM on per-series lag, shifted rolling and calendar features
print('\n=== 5. LightGBM ===')
future_rows = pd.DataFrame([{'series': sid, 'month': month, 'units': np.nan, 'store': sid[:2], 'item': sid[3:]}
                            for sid in monthly.columns for month in FUTURE])
long_extended = pd.concat([long, future_rows], ignore_index=True)
history_features = feat.add_history_features(long_extended)
supervised = {target: feat.make_supervised(history_features, target) for target in ('level', 'yoy')}


def fallback_forecast(used, history, months):
    if used is None:
        return np.full(len(months), np.nan)
    return (models.naive if used == 'naive' else models.seasonal_naive)(history, months).to_numpy()


def run_lightgbm(period, fold, train_end, months, target, method_name):
    assert train_end < months.min(), 'history must end before the forecast window starts'
    rows_all = supervised[target]
    train = feat.training_rows(rows_all, train_end)
    assert train['target_month'].max() <= train_end
    model = feat.fit_lightgbm(train)
    origin_rows = rows_all[rows_all['month'] == months[0]].set_index('series')
    frames = []
    for sid in monthly.columns:
        history = history_of(sid, train_end)
        frame = base_row(period, fold, method_name, sid, months, history, monthly[sid].reindex(months))
        used = models.history_rule(history, 'lightgbm')
        if used == 'lightgbm':
            rows = origin_rows.loc[[sid]].sort_values('h')
            assert (rows['target_month'].to_numpy() == months.to_numpy()).all()
            frame['forecast'] = feat.predict_lightgbm(model, rows, target).to_numpy()
        else:
            frame['forecast'] = fallback_forecast(used, history, months)
        frame['used_method'] = 'lightgbm' if used == 'lightgbm' else used
        frame['model_lower'] = frame['model_upper'] = np.nan
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), len(train)


lgbm_parts = []
for f in folds:
    months = pd.date_range(f['test_start'], f['test_end'], freq='MS')
    for target in ('level', 'yoy'):
        frame, n_train = run_lightgbm('backtest', f['fold'], f['train_end'], months, target, f'lightgbm_{target}')
        lgbm_parts.append(frame)
        print(f"Fold {f['fold']} target {target}: {n_train:,} training rows")
lgbm_backtest = pd.concat(lgbm_parts, ignore_index=True)


def geometric_mean(values):
    return float(np.exp(np.log(values).mean()))


snaive_rows = backtest[backtest['method'] == 'seasonal_naive'].set_index(['fold', 'series', 'month'])


def with_snaive_error(errors):
    base = snaive_rows.loc[pd.MultiIndex.from_frame(errors[['fold', 'series', 'month']])]
    return errors.assign(snaive_error=base['forecast'].to_numpy() - base['actual'].to_numpy())


target_rows = []
for target in ('level', 'yoy'):
    rows = lgbm_backtest[(lgbm_backtest['method'] == f'lightgbm_{target}') & (lgbm_backtest['used_method'] == 'lightgbm')]
    errors = with_snaive_error(rows.assign(error=rows['forecast'] - rows['actual']))
    by_series = errors.groupby('series')
    mae_ratio = by_series['error'].apply(lambda e: e.abs().mean()) / by_series['snaive_error'].apply(lambda e: e.abs().mean())
    target_rows.append({'target': target, 'mean_scaled_bias': (errors['error'] / errors['scale']).mean(),
                        'snaive_mean_scaled_bias': (errors['snaive_error'] / errors['scale']).mean(),
                        'geo_mean_mae_ratio': geometric_mean(mae_ratio), 'forecasts': len(errors)})
target_table = pd.DataFrame(target_rows)
lgbm_target = target_table.loc[target_table['mean_scaled_bias'].abs().idxmin(), 'target']
target_table['chosen'] = target_table['target'] == lgbm_target
save_csv(target_table, 'lightgbm_target_comparison.csv')
print(target_table.round(4).to_string(index=False))
print('LightGBM target kept:', lgbm_target)
lightgbm_chosen = lgbm_backtest[lgbm_backtest['method'] == f'lightgbm_{lgbm_target}'].assign(method='lightgbm')
backtest = pd.concat([backtest, lightgbm_chosen], ignore_index=True)


# 6. Metrics by method, fold, series and group, and the champion
def add_status(frame):
    out = frame.copy()
    no_actual = out.groupby(['period', 'fold', 'method', 'series'])['actual'].transform(lambda a: a.isna().all())
    out['status'] = np.select([no_actual, out['used_method'].isna(), out['used_method'] != out['method']],
                              ['not launched', 'not forecastable', 'fallback'], 'model')
    return out


def pooled(part):
    return scores(part['actual'], part['forecast'])


def metrics_table(frame, folds_label='fold'):
    scored = frame[frame['status'].isin(['model', 'fallback'])]
    snaive = scored[scored['method'] == 'seasonal_naive']
    rows = []
    for (method, fold, sid), part in frame.groupby(['method', folds_label, 'series'], sort=False):
        row = {'level': 'series', 'method': method, 'fold': fold, 'group': part['group'].iloc[0], 'series': sid,
               'status': part['status'].iloc[0], 'used_method': part['used_method'].iloc[0],
               'limited_history': bool(part['limited_history'].iloc[0]), 'n_series': 1,
               'n_months': int(part['actual'].notna().sum())}
        if row['status'] in ('model', 'fallback'):
            row.update(pooled(part))
            base = snaive[(snaive[folds_label] == fold) & (snaive['series'] == sid)]
            row['mae_ratio_snaive'] = row['mae'] / pooled(base)['mae']
        rows.append(row)
    for level, keys in (('group', ['method', folds_label, 'group']), ('all', ['method', folds_label])):
        for key, part in scored.groupby(keys, sort=False):
            key = dict(zip(keys, key))
            base = snaive[(snaive[folds_label] == key[folds_label])
                          & snaive['series'].isin(part['series'].unique())
                          & (snaive['group'] == key['group'] if level == 'group' else True)]
            row = {'level': level, **key, 'series': 'all', 'status': 'scored', 'n_series': part['series'].nunique(),
                   'n_months': len(part), 'limited_history': bool(part['limited_history'].any()), **pooled(part)}
            row['mae_ratio_snaive'] = row['mae'] / pooled(base)['mae']
            rows.append(row)
    table = pd.DataFrame(rows)
    table['group'] = table['group'].fillna('all')
    return table


print('\n=== 6. Metrics and champion ===')
backtest = add_status(backtest)
by_fold = metrics_table(backtest)
over_folds = metrics_table(backtest.assign(fold='all'))
backtest_metrics = pd.concat([by_fold, over_folds], ignore_index=True)
column_order = ['level', 'method', 'fold', 'group', 'series', 'status', 'used_method', 'limited_history', 'n_series',
                'n_months', 'mae', 'smape', 'bias', 'mape', 'mae_ratio_snaive']
backtest_metrics = backtest_metrics[column_order]
save_csv(backtest_metrics, 'backtest_metrics.csv')
status_counts = backtest[backtest['h'] == 1].groupby(['method', 'fold', 'status']).size().unstack(fill_value=0)
status_counts.to_csv(OUTPUTS / 'scoring_status_counts.csv')
print(status_counts.to_string())
overall = backtest_metrics[(backtest_metrics['level'] == 'all')]
print(overall.pivot(index='method', columns='fold', values='mae_ratio_snaive').round(3).to_string())
print(overall[overall['fold'] == 'all'][['method', 'n_series', 'mae', 'smape', 'bias', 'mae_ratio_snaive']].round(3).to_string(
    index=False))

series_all = backtest_metrics[(backtest_metrics['level'] == 'series') & (backtest_metrics['fold'] == 'all')
                              & (backtest_metrics['status'] == 'model') & ~backtest_metrics['limited_history']]
champion_scores = {method: geometric_mean(series_all.loc[series_all['method'] == method, 'mae_ratio_snaive'])
                   for method in SIMPLICITY}
best = min(champion_scores.values())
champion = next(m for m in SIMPLICITY if champion_scores[m] <= best * (1 + CHAMPION_MARGIN))
sarima_series_scores = series_all[series_all['series'].isin(sarima_series)]
champion_table = pd.DataFrame({'method': list(champion_scores) + ['sarima'],
                               'geo_mean_mae_ratio': list(champion_scores.values()) + [geometric_mean(
                                   sarima_series_scores.loc[sarima_series_scores['method'] == 'sarima', 'mae_ratio_snaive'])],
                               'series': [series_all['method'].eq(m).sum() for m in champion_scores] +
                                         [sarima_series_scores['method'].eq('sarima').sum()]})
champion_table['candidate'] = champion_table['method'] != 'sarima'
champion_table['champion'] = champion_table['method'] == champion
save_csv(champion_table, 'champion_selection.csv')
print(champion_table.round(4).to_string(index=False))
print('Champion (development backtest only):', champion)

hw_table = pd.DataFrame(hw_variants)
snaive_mae = by_fold[(by_fold['level'] == 'series') & (by_fold['method'] == 'seasonal_naive')].set_index(
    ['fold', 'series'])['mae']
hw_table['mae_ratio'] = hw_table['mae'] / snaive_mae.reindex(pd.MultiIndex.from_frame(hw_table[['fold', 'series']])).to_numpy()
hw_aicc = by_fold[(by_fold['level'] == 'series') & (by_fold['method'] == 'holt_winters') & (by_fold['status'] == 'model')]
both_possible = hw_table.loc[hw_table['seasonal'] == 'mul', ['fold', 'series']].apply(tuple, axis=1)
compare_rows = []
for subset, keys in (('series with no zero months', set(both_possible)),
                     ('series with zero months', set(hw_table[['fold', 'series']].apply(tuple, axis=1)) - set(both_possible))):
    in_subset = lambda frame: frame[['fold', 'series']].apply(tuple, axis=1).isin(keys)
    for variant in ('add', 'mul'):
        part = hw_table[(hw_table['seasonal'] == variant) & in_subset(hw_table)]
        if len(part):
            compare_rows.append({'series_set': subset, 'variant': f'{variant} only', 'fits': len(part),
                                 'geo_mean_mae_ratio': geometric_mean(part['mae_ratio'])})
    part = hw_aicc[in_subset(hw_aicc)]
    compare_rows.append({'series_set': subset, 'variant': 'chosen by AICc', 'fits': len(part),
                         'geo_mean_mae_ratio': geometric_mean(part['mae_ratio_snaive'])})
hw_compare = pd.DataFrame(compare_rows)
save_csv(hw_compare, 'holt_winters_seasonal_comparison.csv')
print(hw_compare.round(4).to_string(index=False))

# hand check: one lag, one shifted rolling mean, MAE and bias for one series and fold
check_series, check_fold = 'S1-I1', 1
check_origin = fold_table.loc[0, 'test_start']
feature_row = history_features[(history_features['series'] == check_series) & (history_features['month'] == check_origin)].iloc[0]
values = monthly[check_series]
hand = backtest[(backtest['series'] == check_series) & (backtest['fold'] == check_fold) & (backtest['method'] == 'holt_winters')]
hand_check = pd.DataFrame([
    {'quantity': 'lag_1 at the fold 1 origin', 'by_hand': values.loc[check_origin - pd.offsets.MonthBegin(1)],
     'pipeline': feature_row['lag_1']},
    {'quantity': 'roll_mean_3 at the fold 1 origin', 'by_hand': values.loc[check_origin - pd.offsets.MonthBegin(3):
                                                                           check_origin - pd.offsets.MonthBegin(1)].mean(),
     'pipeline': feature_row['roll_mean_3']},
    {'quantity': 'Holt-Winters MAE, fold 1', 'by_hand': sum(abs(f - a) for f, a in zip(hand['forecast'], hand['actual'])) / 6,
     'pipeline': by_fold.query("level == 'series' and method == 'holt_winters' and fold == 1 and series == @check_series")['mae'].iloc[0]},
    {'quantity': 'Holt-Winters bias, fold 1', 'by_hand': sum(f - a for f, a in zip(hand['forecast'], hand['actual'])) / 6,
     'pipeline': by_fold.query("level == 'series' and method == 'holt_winters' and fold == 1 and series == @check_series")['bias'].iloc[0]},
])
assert np.allclose(hand_check['by_hand'], hand_check['pipeline'])
hand_check.insert(0, 'series', check_series)
save_csv(hand_check, 'hand_check.csv')
print(hand_check.round(4).to_string(index=False))


# 7. 80% prediction intervals on the backtest
def interval_rows(frame, period):
    scored = frame[frame['status'].isin(['model', 'fallback'])]
    rows = []
    for level, keys in (('all', ['method']), ('group', ['method', 'group']), ('horizon', ['method', 'h'])):
        for key, part in scored.groupby(keys):
            key = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            rows.append({'period': period, 'level': level, **key, 'n_forecasts': len(part),
                         'coverage': coverage(part['actual'], part['lower'], part['upper']),
                         'mean_width': (part['upper'] - part['lower']).mean(),
                         'width_vs_actual': (part['upper'] - part['lower']).mean() / part['actual'].mean()})
    return pd.DataFrame(rows)


def with_model_intervals(frame):
    out = frame.copy()
    model_based = out['model_lower'].notna()
    out.loc[model_based, 'lower'] = out.loc[model_based, 'model_lower']
    out.loc[model_based, 'upper'] = out.loc[model_based, 'model_upper']
    out['interval_source'] = np.where(model_based, 'statsmodels', 'empirical')
    return out


print('\n=== 7. Prediction intervals ===')
# the first fold has no earlier fold, so a window inside its own history gives it errors known at its origin
calibration_months = pd.date_range(end=fold_table.loc[0, 'train_end'], periods=HORIZON, freq='MS')
calibration_end = calibration_months[0] - pd.offsets.MonthBegin(1)
calibration, calibration_details = run_classical('calibration', 0, calibration_end, calibration_months,
                                                 ['naive', 'seasonal_naive', 'holt_winters'])
calibration_lgbm, _ = run_lightgbm('calibration', 0, calibration_end, calibration_months, lgbm_target, 'lightgbm')
calibration = add_status(pd.concat([calibration, calibration_lgbm], ignore_index=True))
calibration_columns = ['period', 'fold', 'method', 'series', 'group', 'month', 'h', 'actual', 'forecast', 'used_method',
                       'status', 'limited_history', 'history_months', 'scale']
save_csv(calibration[calibration_columns].sort_values(['method', 'series', 'month']), 'calibration_forecasts.csv')
print(f'Calibration window {calibration_months[0]:%Y-%m} to {calibration_months[-1]:%Y-%m}, '
      f'history up to {calibration_end:%Y-%m}:', calibration[calibration['h'] == 1]['status'].value_counts().to_dict())
backtest_errors = intervals.own_errors(backtest)
interval_errors = pd.concat([intervals.own_errors(calibration), backtest_errors], ignore_index=True)
pooling_scores = []
for pooling in intervals.POOLING:
    trial = with_model_intervals(intervals.known_before_origin(backtest, interval_errors, pooling))
    trial = trial[trial['status'].isin(['model', 'fallback']) & (trial['interval_source'] == 'empirical')]
    # judged per method and group, so a pool that suits the big series cannot hide poor coverage on small ones
    cells = trial.groupby(['method', 'group']).apply(lambda p: coverage(p['actual'], p['lower'], p['upper']))
    by_group = cells.groupby('group').mean()
    width = trial.groupby('method').apply(lambda p: ((p['upper'] - p['lower']) / p['scale']).mean())
    pooling_scores.append({'pooling': pooling, 'overall_coverage': coverage(trial['actual'], trial['lower'],
                                                                            trial['upper']),
                           'mean_abs_gap_to_80': (cells - INTERVAL_LEVEL).abs().mean(),
                           'worst_cell_coverage': cells.min(), 'mean_scaled_width': width.mean(),
                           **{f'coverage {g}': v for g, v in by_group.items()}})
pooling_table = pd.DataFrame(pooling_scores)
pooling_choice = pooling_table.sort_values(['mean_abs_gap_to_80', 'mean_scaled_width']).iloc[0]['pooling']
pooling_table['chosen'] = pooling_table['pooling'] == pooling_choice
save_csv(pooling_table, 'interval_pooling_choice.csv')
print(pooling_table.round(3).to_string(index=False))
print('Pooling kept:', pooling_choice)
spread = backtest_errors.groupby(['used_method', 'h'])['scaled_residual'].quantile([intervals.LOW_Q, intervals.HIGH_Q])
spread = spread.unstack()
spread.columns = ['q_low', 'q_high']
spread['scaled_width'] = spread['q_high'] - spread['q_low']
save_csv(spread, 'residual_spread_by_horizon.csv', index=True)
print('Scaled 80% residual range by horizon step:')
print(spread['scaled_width'].unstack().round(3).to_string())
backtest = with_model_intervals(intervals.known_before_origin(backtest, interval_errors, pooling_choice))
assert (backtest['lower'].dropna() <= backtest['upper'].dropna()).all()
interval_backtest = interval_rows(backtest, 'backtest')
forecast_columns = ['period', 'fold', 'method', 'series', 'group', 'month', 'h', 'actual', 'forecast', 'lower', 'upper',
                    'used_method', 'status', 'limited_history', 'history_months', 'scale']
save_csv(backtest[forecast_columns].sort_values(['method', 'fold', 'series', 'month']), 'backtest_forecasts.csv')

# 8. Final holdout, opened once after the champion rule was applied
print('\n=== 8. Holdout ===')
holdout, holdout_details = run_classical('holdout', 'holdout', DEV_END, HOLDOUT,
                                         ['naive', 'seasonal_naive', 'holt_winters', 'sarima'])
holdout_lgbm, _ = run_lightgbm('holdout', 'holdout', DEV_END, HOLDOUT, lgbm_target, 'lightgbm')
holdout = add_status(pd.concat([holdout, holdout_lgbm], ignore_index=True))
assert interval_errors['month'].max() < HOLDOUT.min()
holdout = with_model_intervals(intervals.apply_intervals(holdout, interval_errors, pooling_choice))
assert (holdout['lower'] <= holdout['upper']).all()
holdout_metrics = metrics_table(holdout)
save_csv(holdout[forecast_columns].sort_values(['method', 'series', 'month']), 'holdout_forecasts.csv')
holdout_metrics['coverage'] = np.nan
holdout_metrics['mean_width'] = np.nan
for i, row in holdout_metrics.iterrows():
    part = holdout[(holdout['method'] == row['method']) & holdout['status'].isin(['model', 'fallback'])]
    if row['level'] == 'series':
        part = part[part['series'] == row['series']]
    elif row['level'] == 'group':
        part = part[part['group'] == row['group']]
    if len(part):
        holdout_metrics.loc[i, 'coverage'] = coverage(part['actual'], part['lower'], part['upper'])
        holdout_metrics.loc[i, 'mean_width'] = (part['upper'] - part['lower']).mean()
holdout_results = holdout_metrics[holdout_metrics['method'].isin([champion, 'seasonal_naive'])].copy()
holdout_results['role'] = np.where(holdout_results['method'] == champion, 'champion', 'baseline')
holdout_results = holdout_results[['role'] + column_order[:-1] + ['mae_ratio_snaive', 'coverage', 'mean_width']]
save_csv(holdout_results, 'holdout_results.csv')
save_csv(holdout_metrics[holdout_metrics['level'] != 'series'], 'holdout_all_methods.csv')
holdout_all = holdout_metrics[holdout_metrics['level'] == 'all'].set_index('method')
print(holdout_all[['n_series', 'mae', 'smape', 'bias', 'mae_ratio_snaive', 'coverage', 'mean_width']].round(3).to_string())
interval_evaluation = pd.concat([interval_backtest, interval_rows(holdout, 'holdout')], ignore_index=True)
interval_evaluation['interval_source'] = np.where(interval_evaluation['method'] == 'sarima', 'statsmodels',
                                                  f'empirical, pooled by {pooling_choice}')
save_csv(interval_evaluation, 'interval_evaluation.csv')
print(interval_evaluation[interval_evaluation['level'] == 'all'].round(3).to_string(index=False))

# 9. Future forecast: the champion refitted on all 60 months
print('\n=== 9. Future forecast ===')
last_month = monthly.index.max()
if champion == 'lightgbm':
    future, _ = run_lightgbm('future', 'future', last_month, FUTURE, lgbm_target, 'lightgbm')
else:
    future, future_details = run_classical('future', 'future', last_month, FUTURE, [champion])
    holdout_details += future_details
all_errors = pd.concat([interval_errors, intervals.own_errors(holdout)], ignore_index=True)
future = intervals.apply_intervals(future, all_errors, pooling_choice)
assert (future['lower'] <= future['forecast']).all() and (future['forecast'] <= future['upper']).all()
assert future['forecast'].notna().all() and len(future) == len(monthly.columns) * len(FUTURE)
forecast_future = future.assign(item_name=future['item'].map({k: v['name'] for k, v in ITEMS.items()}))
forecast_future = forecast_future[['series', 'store', 'item', 'item_name', 'group', 'month', 'forecast', 'lower',
                                   'upper', 'used_method', 'limited_history', 'history_months']]
forecast_future = forecast_future.rename(columns={'lower': 'lower_80', 'upper': 'upper_80', 'used_method': 'method_used'})
save_csv(forecast_future, 'forecast_future.csv')
print(forecast_future.groupby(['method_used', 'limited_history']).size().to_string())
print(forecast_future.head(6).to_string(index=False))
save_csv(pd.concat([details_table, pd.DataFrame(calibration_details + holdout_details)], ignore_index=True),
         'model_fit_details.csv')
warnings_table = pd.DataFrame(fit_notes)
warnings_table.to_csv(OUTPUTS / 'fit_warnings.csv', index=False)
print('Fitting warnings recorded:')
print(warnings_table.groupby(['method', 'warning'])['chosen'].agg(['size', 'sum']).rename(
    columns={'size': 'fits', 'sum': 'in the chosen model'}).to_string() if len(warnings_table) else 'none')

# 10. Figures and report
print('\n=== 10. Figures and report ===')
fig, axes = plt.subplots(len(sarima_series), 2, figsize=(11, 2.4 * len(sarima_series)))
fold3 = details_table[(details_table['method'] == 'sarima') & (details_table['fold'] == N_FOLDS)].set_index('series')
for row, sid in enumerate(sarima_series):
    d, D = int(fold3.loc[sid, 'd']), int(fold3.loc[sid, 'D'])
    stationary = models.difference(history_of(sid, fold_table.loc[N_FOLDS - 1, 'train_end']), d, D)
    lags = min(18, len(stationary) // 2 - 1)
    plot_acf(stationary, lags=lags, ax=axes[row, 0], title=f'{sid} ACF (d={d}, D={D})')
    plot_pacf(stationary, lags=lags, ax=axes[row, 1], title=f'{sid} PACF (d={d}, D={D})')
    for ax in axes[row]:
        ax.set_xlabel('lag (months)')
        ax.set_ylabel('correlation')
fig.suptitle(f'ACF and PACF of the differenced training data, fold {N_FOLDS} (95% band shaded)')
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(FIGURES / 'sarima_acf_pacf.png', dpi=110)
plt.close(fig)

fan_series = ['S3-I2', 'S2-I5', 'S1-I6']
fig, axes = plt.subplots(1, len(fan_series), figsize=(15, 4.4))
for ax, sid in zip(axes, fan_series):
    actual = monthly[sid].loc['2021-01-01':].dropna()
    part = forecast_future[forecast_future['series'] == sid]
    ax.plot(actual.index, actual.values, color='#191919', marker='o', markersize=3, label='actual units')
    ax.plot(part['month'], part['forecast'], color='#257de0', marker='o', markersize=3,
            label=f"forecast ({METHOD_NAMES[part['method_used'].iloc[0]]})")
    ax.fill_between(part['month'], part['lower_80'], part['upper_80'], color='#257de0', alpha=0.2,
                    label='80% prediction interval')
    ax.set_title(f"{sid} {ITEMS[sid[3:]]['name']}\n({series_group[sid]})", fontsize=9)
    ax.set_ylabel('units per month')
    ax.set_xlabel('month')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left', fontsize=8)
    ax.tick_params(axis='x', labelrotation=45)
fig.suptitle('Forecast for January to June 2024 with the 80% prediction interval')
fig.tight_layout()
fig.savefig(FIGURES / 'fan_chart.png', dpi=120)
plt.close(fig)

make_report.build()
print('Saved report/forecast_report.md')
runtime = time.time() - start
print(f'Run time: {runtime:.1f} seconds')
