import pandas as pd
from lightgbm import LGBMRegressor

from config import HORIZON, LAGS, LGBM_PARAMS, ROLL_WINDOWS

LAG_COLUMNS = [f'lag_{k}' for k in LAGS]
ROLL_COLUMNS = [f'roll_mean_{w}' for w in ROLL_WINDOWS]
MODEL_FEATURES = (['h', 'target_month_of_year', 'store', 'item', 'seasonal_lag_scaled']
                  + [f'{c}_scaled' for c in LAG_COLUMNS + ROLL_COLUMNS])


def add_history_features(long, leaky=False):
    """Features of the row for month m use only months before m, computed inside each series."""
    frame = long.sort_values(['series', 'month']).reset_index(drop=True)
    by_series = frame.groupby('series', sort=False)['units']
    for k, column in zip(LAGS, LAG_COLUMNS):
        frame[column] = by_series.shift(k)
    for window, column in zip(ROLL_WINDOWS, ROLL_COLUMNS):
        if leaky:
            frame[column] = by_series.transform(lambda s: s.rolling(window).mean())
        else:
            frame[column] = by_series.transform(lambda s: s.shift(1).rolling(window).mean())
    # each row is scaled by its own past level, so one model can learn from big and small series together
    frame['scale'] = by_series.transform(lambda s: s.shift(1).rolling(12, min_periods=1).mean()).clip(lower=1)
    return frame


def make_supervised(features, target):
    """One row per series, origin month and horizon step; the origin is the first month to forecast."""
    actual = features.set_index(['series', 'month'])['units']
    parts = []
    for h in range(1, HORIZON + 1):
        part = features.copy()
        part['h'] = h
        part['target_month'] = part['month'] + pd.offsets.MonthBegin(h - 1)
        # the same calendar month a year earlier is lag 13 - h from the origin, always in the past
        part['seasonal_lag'] = part[f'lag_{13 - h}']
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    rows['actual'] = actual.reindex(pd.MultiIndex.from_arrays([rows['series'], rows['target_month']])).to_numpy()
    rows['target_month_of_year'] = rows['target_month'].dt.month
    rows['store'] = rows['store'].astype('category')
    rows['item'] = rows['item'].astype('category')
    rows['seasonal_lag_scaled'] = rows['seasonal_lag'] / rows['scale']
    for column in LAG_COLUMNS + ROLL_COLUMNS:
        rows[f'{column}_scaled'] = rows[column] / rows['scale']
    if target == 'level':
        rows['target'] = rows['actual'] / rows['scale']
    else:
        rows['target'] = (rows['actual'] - rows['seasonal_lag']) / rows['scale']
    return rows


def training_rows(supervised, train_end):
    keep = (supervised['target_month'] <= train_end) & supervised['lag_12'].notna() & supervised['actual'].notna()
    return supervised[keep]


def fit_lightgbm(train):
    return LGBMRegressor(**LGBM_PARAMS).fit(train[MODEL_FEATURES], train['target'])


def predict_lightgbm(model, rows, target):
    predicted = model.predict(rows[MODEL_FEATURES]) * rows['scale']
    if target == 'yoy':
        predicted = predicted + rows['seasonal_lag']
    return predicted.clip(lower=0)
