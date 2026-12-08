import platform
import time

import matplotlib
import numpy as np
import pandas as pd
import lightgbm
import sklearn
import statsmodels

import data_prep
from config import DAILY_FILE, FIGURES, OUTPUTS, REPORT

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
print(f'Run time: {time.time() - start:.1f} seconds')
