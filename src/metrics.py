import numpy as np

# error = forecast - actual everywhere, so a positive bias means over-forecasting


def mae(actual, forecast):
    return float(np.mean(np.abs(np.asarray(forecast, float) - np.asarray(actual, float))))


def bias(actual, forecast):
    return float(np.mean(np.asarray(forecast, float) - np.asarray(actual, float)))


def smape(actual, forecast):
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    denominator = np.abs(actual) + np.abs(forecast)
    # a month where both are zero is a perfect forecast, so it counts as 0 instead of 0 / 0
    ratio = np.divide(2 * np.abs(forecast - actual), denominator, out=np.zeros_like(actual), where=denominator > 0)
    return float(np.mean(ratio) * 100)


def mape(actual, forecast):
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    if (actual <= 0).any():
        return np.nan
    return float(np.mean(np.abs((forecast - actual) / actual)) * 100)


def coverage(actual, lower, upper):
    actual = np.asarray(actual, float)
    return float(np.mean((actual >= np.asarray(lower, float)) & (actual <= np.asarray(upper, float))))


def scores(actual, forecast):
    return {'mae': mae(actual, forecast), 'smape': smape(actual, forecast), 'bias': bias(actual, forecast),
            'mape': mape(actual, forecast)}
