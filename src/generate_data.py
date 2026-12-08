import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (DAILY_FILE, DAILY_NOISE, END, FIGURES, ITEMS, LAUNCH_RAMP_MONTHS, MONTHLY_NOISE, OUTAGE, SEED,
                    START, STORES, WEEKDAY_EFFECT)


def series_rate(dates, store_scale, item):
    years = (dates - pd.Timestamp(START)).days.to_numpy() / 365.25
    trend = (1 + item['growth']) ** years
    phase = dates.day_of_year.to_numpy() / 365.25 - (item['peak'] - 0.5) / 12
    season = 1 + item['season'] * np.cos(2 * np.pi * phase)
    weekday = np.array(WEEKDAY_EFFECT)[dates.day_of_week]
    launch = pd.Timestamp(item['launch'])
    months_live = ((dates.year - launch.year) * 12 + dates.month - launch.month).to_numpy()
    # a new item builds up over its first months; items sold from the start have no ramp
    ramp = np.minimum(1, (months_live + 1) / LAUNCH_RAMP_MONTHS) if launch > pd.Timestamp(START) else 1
    return item['base'] * store_scale * trend * season * weekday * ramp


def generate(rng):
    frames = []
    for store, store_scale in STORES.items():
        for item_id, item in ITEMS.items():
            dates = pd.date_range(item['launch'], END, freq='D')
            rate = series_rate(dates, store_scale, item)
            # one shock per month plus day-to-day noise, so months are not perfectly smooth
            month_code = (dates.year - dates.year.min()) * 12 + dates.month
            shocks = np.exp(rng.normal(0, MONTHLY_NOISE, month_code.max() + 1))[month_code]
            daily = rng.gamma(1 / DAILY_NOISE ** 2, DAILY_NOISE ** 2, len(dates))
            units = rng.poisson(rate * shocks * daily)
            frames.append(pd.DataFrame({'date': dates, 'store': store, 'item': item_id, 'units': units}))
    sales = pd.concat(frames, ignore_index=True)
    outage = (sales['store'] == OUTAGE['store']) & sales['date'].between(OUTAGE['start'], OUTAGE['end'])
    return sales[~outage].sort_values(['date', 'store', 'item']).reset_index(drop=True)


def plot_samples(sales):
    monthly = (sales.set_index('date').groupby(['store', 'item'])['units'].resample('MS').sum())
    picks = [('S1', 'I2'), ('S3', 'I5'), ('S1', 'I6')]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, (store, item) in zip(axes, picks):
        series = monthly.loc[(store, item)]
        ax.plot(series.index, series.values, marker='o', markersize=3, color='#257de0', label='units per month')
        ax.set_title(f"{store} - {item} {ITEMS[item]['name']}")
        ax.set_ylabel('units per month')
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left')
    axes[-1].set_xlabel('month')
    fig.suptitle('Three sample series from the generated data')
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / 'sample_series.png', dpi=120)
    plt.close(fig)


def main():
    sales = generate(np.random.default_rng(SEED))
    assert sales['units'].ge(0).all() and pd.api.types.is_integer_dtype(sales['units'])
    DAILY_FILE.parent.mkdir(exist_ok=True)
    sales.to_csv(DAILY_FILE, index=False, date_format='%Y-%m-%d')
    plot_samples(sales)
    print(f"Saved {DAILY_FILE.name}: {len(sales):,} rows, {sales['date'].min().date()} to {sales['date'].max().date()}, "
          f"{sales['store'].nunique()} stores x {sales['item'].nunique()} items, units {sales['units'].min()} to "
          f"{sales['units'].max()}")
    print(sales.dtypes.to_string())


if __name__ == '__main__':
    main()
