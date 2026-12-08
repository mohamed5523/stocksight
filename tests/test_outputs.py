import pandas as pd
import pytest

from config import FUTURE, HOLDOUT, OUTPUTS


def read(name):
    path = OUTPUTS / name
    if not path.exists():
        pytest.skip('run python src/run_pipeline.py first')
    return pd.read_csv(path)


def test_future_forecast_has_one_row_per_series_and_month_with_valid_bounds():
    future = read('forecast_future.csv')
    assert len(future) == 30 * len(FUTURE) and not future.duplicated(['series', 'month']).any()
    assert set(pd.to_datetime(future['month'])) == set(FUTURE)
    assert (future['lower_80'] <= future['forecast']).all() and (future['forecast'] <= future['upper_80']).all()
    assert (future['lower_80'] >= 0).all()


def test_short_history_series_are_flagged_and_never_dropped():
    future = read('forecast_future.csv')
    metrics = read('backtest_metrics.csv')
    new_item = future['item'] == 'I6'
    assert future.loc[new_item, 'limited_history'].all() and not future.loc[~new_item, 'limited_history'].any()
    series_rows = metrics[(metrics['level'] == 'series') & metrics['series'].str.endswith('I6')]
    assert set(series_rows['series']) == {f'S{i}-I6' for i in range(1, 6)}
    assert series_rows['limited_history'].all()


def test_holdout_coverage_uses_the_holdout_months_only():
    holdout = read('holdout_results.csv')
    folds = read('fold_dates.csv')
    assert pd.to_datetime(folds['test_end']).max() < HOLDOUT.min()
    assert (holdout.loc[holdout['level'] == 'all', 'n_months'] == 30 * len(HOLDOUT)).all()


def test_interval_bounds_are_ordered_in_every_forecast_file():
    for name, lower, upper in (('backtest_forecasts.csv', 'lower', 'upper'), ('holdout_forecasts.csv', 'lower', 'upper'),
                               ('forecast_future.csv', 'lower_80', 'upper_80')):
        frame = read(name).dropna(subset=[lower, upper])
        assert (frame[lower] <= frame[upper]).all() and (frame[lower] >= 0).all(), name


def test_coverage_matches_the_forecasts_of_the_right_months():
    evaluation = read('interval_evaluation.csv')
    folds = read('fold_dates.csv')
    for period, name in (('backtest', 'backtest_forecasts.csv'), ('holdout', 'holdout_forecasts.csv')):
        forecasts = read(name).dropna(subset=['forecast'])
        months = pd.to_datetime(forecasts['month'])
        if period == 'holdout':
            assert set(months) == set(HOLDOUT)
        else:
            assert months.min() == pd.Timestamp(folds['test_start'].min()) and months.max() < HOLDOUT.min()
        inside = (forecasts['actual'] >= forecasts['lower']) & (forecasts['actual'] <= forecasts['upper'])
        recomputed = inside.groupby(forecasts['method']).mean().round(3)
        reported = evaluation[(evaluation['period'] == period) & (evaluation['level'] == 'all')].set_index('method')['coverage']
        pd.testing.assert_series_equal(recomputed.sort_index(), reported.sort_index(), check_names=False)


def test_short_history_series_are_flagged_in_every_output():
    new_series = {f'S{i}-I6' for i in range(1, 6)}
    for name in ('backtest_forecasts.csv', 'holdout_forecasts.csv', 'holdout_results.csv', 'backtest_metrics.csv'):
        frame = read(name)
        rows = frame[frame['series'].isin(new_series)]
        assert not rows.empty and rows['limited_history'].all(), name
        assert not frame.loc[frame['series'].str.match(r'S\d-I[1-5]$'), 'limited_history'].any(), name
