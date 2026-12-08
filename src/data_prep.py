import numpy as np
import pandas as pd

from config import DAILY_FILE, END, ITEMS, START, STORES


def series_id(store, item):
    return f'{store}-{item}'


def load_daily():
    daily = pd.read_csv(DAILY_FILE, parse_dates=['date'], dtype={'store': str, 'item': str, 'units': 'int64'})
    assert not daily.duplicated(['date', 'store', 'item']).any()
    daily['series'] = daily['store'] + '-' + daily['item']
    return daily


def completeness_check(daily):
    months = pd.date_range(START, END, freq='MS')
    observed = daily.groupby(['series', daily['date'].dt.to_period('M').dt.start_time])['date'].nunique()
    rows = []
    for store in STORES:
        for item, info in ITEMS.items():
            sid = series_id(store, item)
            for month in months:
                expected = month.days_in_month
                seen = int(observed.get((sid, month), 0))
                if seen == expected:
                    continue
                before_launch = month < pd.Timestamp(info['launch'])
                rows.append({'series': sid, 'month': month.date(), 'expected_days': expected, 'observed_days': seen,
                             'status': 'before launch' if before_launch else 'days missing',
                             'decision': 'left empty: the item was not sold yet' if before_launch else
                             'month total scaled up by expected / observed days'})
    return pd.DataFrame(rows)


def monthly_table(daily, check):
    monthly = (daily.set_index('date').groupby('series')['units'].resample('MS').sum()
               .unstack('series').reindex(pd.date_range(START, END, freq='MS')))
    monthly = monthly.astype(float)
    for row in check.itertuples():
        month = pd.Timestamp(row.month)
        if row.status == 'before launch':
            monthly.loc[month, row.series] = np.nan
        else:
            # the missing days are filled with the same month's own daily average, which is known at that time
            monthly.loc[month, row.series] = round(monthly.loc[month, row.series] * row.expected_days / row.observed_days)
    monthly.index.name = 'month'
    return monthly[sorted(monthly.columns)]


def to_long(monthly):
    long = monthly.stack(future_stack=True).rename('units').reset_index()
    long['store'] = long['series'].str[:2]
    long['item'] = long['series'].str[3:]
    return long.sort_values(['series', 'month']).reset_index(drop=True)


def history_months(series_values):
    return int(series_values.notna().sum())
