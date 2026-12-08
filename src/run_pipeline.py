import math
import platform
import time

import matplotlib
import numpy as np
import pandas as pd
import lightgbm
import sklearn
import statsmodels
from sklearn.preprocessing import StandardScaler

import data_prep
from folds import make_folds
import features as feat
import grouping
import models
from config import (DAILY_FILE, DEV_END, FIGURES, FUTURE, GROUP_MIN_ARI, HOLDOUT, ITEMS, LIMITED_GROUP,
                    MIN_MONTHS_MODEL, MIN_SARIMA_SERIES, OUTPUTS, REPORT)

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
print(f'Run time: {time.time() - start:.1f} seconds')
