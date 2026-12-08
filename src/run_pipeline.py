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
import grouping
from config import (DAILY_FILE, DEV_END, FIGURES, FUTURE, GROUP_MIN_ARI, HOLDOUT, ITEMS, LIMITED_GROUP,
                    MIN_SARIMA_SERIES, OUTPUTS, REPORT)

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
print(f'Run time: {time.time() - start:.1f} seconds')
