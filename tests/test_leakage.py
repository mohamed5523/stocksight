import numpy as np
import pandas as pd
import pytest

import data_prep
import features as feat
from config import DAILY_FILE, DEV_END, HOLDOUT
from folds import check_folds, make_folds

FEATURE_COLUMNS = feat.LAG_COLUMNS + feat.ROLL_COLUMNS + ['scale']


def real_panel():
    if not DAILY_FILE.exists():
        pytest.skip('run python src/generate_data.py first')
    daily = data_prep.load_daily()
    return data_prep.to_long(data_prep.monthly_table(daily, data_prep.completeness_check(daily)))


def origins():
    dev_months = pd.date_range('2019-01-01', DEV_END, freq='MS')
    return list(make_folds(dev_months)['test_start']) + [HOLDOUT.min()]


def changed_columns(panel, origin, leaky=False):
    """Columns of the origin rows that change when every target value from the origin onward is changed."""
    before = feat.add_history_features(panel, leaky=leaky)
    changed = panel.copy()
    changed.loc[changed['month'] >= origin, 'units'] += 1000
    after = feat.add_history_features(changed, leaky=leaky)
    rows_before = before[before['month'] == origin].set_index('series')[FEATURE_COLUMNS]
    rows_after = after[after['month'] == origin].set_index('series')[FEATURE_COLUMNS]
    return [c for c in FEATURE_COLUMNS if not np.allclose(rows_before[c], rows_after[c], equal_nan=True)]


@pytest.mark.parametrize('origin', origins())
def test_origin_features_ignore_the_target_from_the_origin_on(origin):
    assert changed_columns(real_panel(), origin) == []


@pytest.mark.parametrize('origin', origins())
def test_supervised_rows_at_the_origin_ignore_the_future(origin):
    panel = real_panel()
    changed = panel.copy()
    changed.loc[changed['month'] >= origin, 'units'] += 1000
    columns = feat.MODEL_FEATURES + ['scale', 'seasonal_lag']
    before = feat.make_supervised(feat.add_history_features(panel), 'yoy')
    after = feat.make_supervised(feat.add_history_features(changed), 'yoy')
    rows_before = before[before['month'] == origin].sort_values(['series', 'h'])[columns]
    rows_after = after[after['month'] == origin].sort_values(['series', 'h'])[columns]
    pd.testing.assert_frame_equal(rows_before.reset_index(drop=True), rows_after.reset_index(drop=True))


def test_the_check_catches_an_unshifted_rolling_mean():
    assert set(changed_columns(real_panel(), origins()[0], leaky=True)) == set(feat.ROLL_COLUMNS)


@pytest.mark.xfail(strict=True, reason='deliberately leaky feature: a rolling mean without shift must fail the test')
def test_leaky_feature_fails_the_leakage_test():
    assert changed_columns(real_panel(), origins()[0], leaky=True) == []


def test_lags_and_rolling_means_stay_inside_each_series():
    months = pd.date_range('2020-01-01', periods=4, freq='MS')
    panel = pd.DataFrame({'series': ['S1-I1'] * 4 + ['S2-I5'] * 4, 'store': ['S1'] * 4 + ['S2'] * 4,
                          'item': ['I1'] * 4 + ['I5'] * 4, 'month': list(months) * 2,
                          'units': [10.0, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 4.0]})
    out = feat.add_history_features(panel).set_index(['series', 'month'])
    # first month of the second series: nothing from the first series may leak in
    assert np.isnan(out.loc[('S2-I5', months[0]), 'lag_1'])
    assert out.loc[('S2-I5', months[1]), 'lag_1'] == 1.0
    assert out.loc[('S1-I1', months[3]), 'lag_2'] == 20.0
    assert out.loc[('S2-I5', months[3]), 'roll_mean_3'] == (1.0 + 2.0 + 3.0) / 3
    assert out.loc[('S1-I1', months[3]), 'roll_mean_3'] == (10.0 + 20.0 + 30.0) / 3
    assert np.isnan(out.loc[('S2-I5', months[2]), 'roll_mean_3'])


def test_folds_train_before_they_test_and_stay_out_of_the_holdout():
    fold_table = make_folds(pd.date_range('2019-01-01', DEV_END, freq='MS'))
    assert len(fold_table) == 3
    assert (fold_table['train_end'] < fold_table['test_start']).all()
    assert fold_table['test_end'].max() < HOLDOUT.min()


def test_fold_check_fails_on_overlapping_dates():
    fold_table = make_folds(pd.date_range('2019-01-01', DEV_END, freq='MS'))
    overlapping = fold_table.copy()
    overlapping.loc[0, 'train_end'] = overlapping.loc[0, 'test_start']
    with pytest.raises(AssertionError):
        check_folds(overlapping)
