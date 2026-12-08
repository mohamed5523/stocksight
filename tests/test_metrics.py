import numpy as np

from metrics import bias, coverage, mae, mape, smape


def test_bias_is_forecast_minus_actual():
    assert bias([10, 10], [12, 14]) == 3.0
    assert bias([10, 10], [8, 6]) == -3.0


def test_mae_by_hand():
    assert mae([10, 20, 30], [12, 18, 30]) == (2 + 2 + 0) / 3


def test_smape_with_zero_actuals():
    assert smape([0, 0], [0, 0]) == 0.0
    assert smape([0], [2]) == 200.0
    assert np.isclose(smape([100], [110]), 2 * 10 / 210 * 100)


def test_mape_is_left_out_when_an_actual_is_zero():
    assert np.isnan(mape([0, 5], [1, 5]))
    assert mape([100, 50], [110, 50]) == 5.0


def test_coverage_counts_the_bounds_as_inside():
    assert coverage([5, 10, 20], [5, 0, 0], [10, 9, 25]) == 2 / 3
