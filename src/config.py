from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
OUTPUTS = ROOT / 'outputs'
FIGURES = ROOT / 'figures'
REPORT = ROOT / 'report'
DAILY_FILE = DATA / 'daily_sales.csv'

SEED = 42

# data generator
START, END = '2019-01-01', '2023-12-31'
STORES = {'S1': 1.00, 'S2': 0.75, 'S3': 1.35, 'S4': 0.55, 'S5': 0.90}
# base units per day, yearly growth, size of the yearly swing, peak month, launch date
ITEMS = {
    'I1': {'name': 'Rice 5 kg', 'base': 30.0, 'growth': 0.04, 'season': 0.10, 'peak': 3, 'launch': START},
    'I2': {'name': 'Bottled water 6-pack', 'base': 25.0, 'growth': 0.06, 'season': 0.35, 'peak': 7, 'launch': START},
    'I3': {'name': 'Black tea 250 g', 'base': 14.0, 'growth': 0.02, 'season': 0.25, 'peak': 1, 'launch': START},
    'I4': {'name': 'Laundry detergent 3 kg', 'base': 8.0, 'growth': 0.03, 'season': 0.08, 'peak': 10, 'launch': START},
    'I5': {'name': 'Umbrella', 'base': 0.09, 'growth': 0.0, 'season': 0.95, 'peak': 1, 'launch': START},
    'I6': {'name': 'Iced coffee can', 'base': 12.0, 'growth': 0.10, 'season': 0.30, 'peak': 7, 'launch': '2022-07-01'},
}
WEEKDAY_EFFECT = [0.92, 0.92, 0.92, 0.95, 1.25, 1.15, 0.95]  # Monday to Sunday, Friday and Saturday are the weekend
MONTHLY_NOISE = 0.07
DAILY_NOISE = 0.15
LAUNCH_RAMP_MONTHS = 3
OUTAGE = {'store': 'S4', 'start': '2021-03-15', 'end': '2021-03-21'}

# plan, written before modelling
HORIZON = 6
N_FOLDS = 3
DEV_END = pd.Timestamp('2023-06-01')
HOLDOUT = pd.date_range('2023-07-01', '2023-12-01', freq='MS')
FUTURE = pd.date_range('2024-01-01', '2024-06-01', freq='MS')
INTERVAL_LEVEL = 0.80
SEASON = 12
MIN_MONTHS_MODEL = 24
MIN_MONTHS_SEASONAL_NAIVE = 12
CHAMPION_MARGIN = 0.02
SIMPLICITY = ['naive', 'seasonal_naive', 'holt_winters', 'lightgbm']
METHOD_NAMES = {'naive': 'naive', 'seasonal_naive': 'seasonal naive', 'holt_winters': 'Holt-Winters',
                'sarima': 'SARIMA', 'lightgbm': 'LightGBM'}

# grouping
GROUP_K_RANGE = range(2, 7)
GROUP_SEEDS = range(10)
GROUP_SUBSAMPLES = 20
GROUP_SUBSAMPLE_FRAC = 0.8
GROUP_MIN_ARI = 0.8
FAST_MOVER_UNITS = 50
MIN_SARIMA_SERIES = 6
LIMITED_GROUP = 'Limited history'

# models
LGBM_PARAMS = {'n_estimators': 300, 'learning_rate': 0.05, 'num_leaves': 15, 'min_child_samples': 20,
               'random_state': SEED, 'deterministic': True, 'force_row_wise': True, 'verbose': -1}
LAGS = range(1, 13)
ROLL_WINDOWS = (3, 6, 12)
SARIMA_MAX_PQ = 2
ADF_ALPHA = 0.05
SEASONAL_STRENGTH_MIN = 0.3
LJUNG_BOX_LAG = 12
