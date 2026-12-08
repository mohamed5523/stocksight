import pandas as pd

from config import FUTURE, HOLDOUT, LIMITED_GROUP, METHOD_NAMES, OUTPUTS, REPORT


def read(name):
    return pd.read_csv(OUTPUTS / name)


def pct(value):
    return f'{value * 100:.1f}%'


def build():
    champion_table = read('champion_selection.csv')
    champion = champion_table.loc[champion_table['champion'], 'method'].iloc[0]
    holdout = read('holdout_results.csv')
    hold_all = holdout[holdout['level'] == 'all'].set_index('role')
    hold_group = holdout[holdout['level'] == 'group'].set_index(['role', 'group'])
    backtest = read('backtest_metrics.csv')
    bt_all = backtest[(backtest['level'] == 'all') & (backtest['fold'] == 'all')].set_index('method')
    intervals = read('interval_evaluation.csv')
    cov = intervals[intervals['level'] == 'all'].set_index(['period', 'method'])['coverage']
    hold_methods = read('holdout_all_methods.csv')
    hold_methods = hold_methods[hold_methods['level'] == 'all'].set_index('method')
    future = read('forecast_future.csv')
    folds = read('fold_dates.csv')
    first_test, last_test = pd.Timestamp(folds['test_start'].min()), pd.Timestamp(folds['test_end'].max())
    umbrella_top = future.loc[future['item'] == 'I5', 'upper_80'].max()
    flagged = future.loc[future['limited_history'], 'series'].nunique()
    groups = holdout['group'].loc[(holdout['level'] == 'group') & (holdout['group'] != LIMITED_GROUP)].unique()

    name = METHOD_NAMES[champion]
    champ, base = hold_all.loc['champion'], hold_all.loc['baseline']
    gain = 1 - champ['mae_ratio_snaive']
    direction = 'too low' if champ['bias'] < 0 else 'too high'
    limited = hold_group.loc[('champion', LIMITED_GROUP)]
    fast = [g for g in groups if g.startswith('Fast')][0]
    slow = [g for g in groups if g.startswith('Slow')][0]
    better_later = [METHOD_NAMES[m] for m in ['naive', 'seasonal_naive', 'holt_winters', 'lightgbm']
                    if m != champion and hold_methods.loc[m, 'mae'] < champ['mae']]
    later_note = (f"{' and '.join(better_later)} did slightly better than {name} on the final check, but the champion was "
                  'fixed before that check and is not changed afterwards.') if better_later else ''
    short_of_target = champ['coverage'] < 0.8
    limited_share = limited['bias'] * limited['n_series'] / (champ['bias'] * champ['n_series'])

    rows = []
    for method in ['seasonal_naive', 'naive', 'holt_winters', 'lightgbm', 'sarima']:
        score = champion_table.set_index('method').loc[method, 'geo_mean_mae_ratio']
        label = METHOD_NAMES[method] + (' (champion)' if method == champion else '') + (
            ' (6 series)' if method == 'sarima' else '')
        rows.append(f"| {label} | {score:.3f} | {bt_all.loc[method, 'bias']:.2f} | {pct(cov[('backtest', method)])} | "
                    f"{hold_methods.loc[method, 'mae']:.2f} | {hold_methods.loc[method, 'bias']:.2f} | "
                    f"{pct(cov[('holdout', method)])} |")
    group_lines = [f"- **{g}:** {name} MAE {hold_group.loc[('champion', g), 'mae']:.2f} against "
                   f"{hold_group.loc[('baseline', g), 'mae']:.2f} for last year's copy, interval coverage "
                   f"{pct(hold_group.loc[('champion', g), 'coverage'])}." for g in groups]

    report = f"""# NileMart demand forecast, {FUTURE.min():%B %Y} to {FUTURE.max():%B %Y}

For the inventory planner. 30 store-item series (5 stores x 6 items), monthly units. The sales data is synthetic.

## What to do

1. **Order from the forecast in `forecast_future.csv`.** It gives, for every store and item, the expected units per month
   and an 80% range. {name} is used for {30 - flagged} series; the {flagged} iced coffee series have only 18 months of
   sales, so they use last year's same month (marked `limited_history`).
2. **Use the range for safety stock.** On the past test windows the real sales fell inside the 80% range in
   {pct(cov[('backtest', champion)])} of months, and in {pct(champ['coverage'])} on the final check. For the fast movers,
   order the point forecast and hold safety stock up to the upper bound where running out costs more than holding
   extra stock. For umbrellas the whole range is small (the highest upper bound is {umbrella_top:.2f} units a month),
   so stocking to the upper bound costs little.
3. **Lean slightly {'upwards' if champ['bias'] < 0 else 'downwards'}.** Over all series the forecasts were {direction} by {abs(champ['bias']):.2f} units per
   store-item-month on the final check (last year's copy: {abs(base['bias']):.2f}). {'Most' if limited_share > 0.5 else 'Part'}
   of it comes from iced coffee (point 4); on the fast movers the bias was {hold_group.loc[('champion', fast), 'bias']:.2f} units (last year's copy:
   {hold_group.loc[('baseline', fast), 'bias']:.2f}) and on umbrellas {hold_group.loc[('champion', slow), 'bias']:.2f}.
4. **Review iced coffee by hand.** Copying last year {('under' if limited['bias'] < 0 else 'over')}-forecast it by
   {abs(limited['bias']):.2f} units a month on the final check; the months it copied were its first six months on sale.

## How good is it

The method was chosen on three past test windows ({first_test:%B %Y} to {last_test:%B %Y}) and then checked once on
{HOLDOUT.min():%B} to {HOLDOUT.max():%B %Y}, which was not used to choose it. On that final check {name} has a mean absolute
error of {champ['mae']:.2f} units against {base['mae']:.2f} for copying last year (seasonal naive): **{pct(gain)} lower**.

| Method | Past windows: error vs last year's copy (1 = same) | Past windows: bias | Past windows: 80% range hit | Final check: MAE | Final check: bias | Final check: 80% range hit |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

The error score is the geometric mean over full-history series of each method's MAE divided by the MAE of last year's
copy (below 1 is better). Bias is forecast minus actual in units (negative means too low). SARIMA was fitted on 6
representative series only. {later_note}

{chr(10).join(group_lines)}

![Forecast with the 80% range for three example series](../figures/fan_chart.png)

## Limitations

- The data is generated, with no prices, promotions, holidays or weather, so the results show the method, not real
  NileMart performance, and sudden demand shocks cannot be foreseen.
- Three past test windows give few errors per series. The range held the real sales in {pct(champ['coverage'])} of
  months on the final check{', below the 80% target, so it is somewhat too narrow' if short_of_target else ''}. The rule
  for the range was revised after that check had been seen during development, so it is not a fully independent test.
- Series with less than 24 months of sales (iced coffee) fall back to last year's copy and are less reliable.
- The forecasts for stores and items are made separately and are not forced to add up to a chain total.
"""
    (REPORT / 'forecast_report.md').write_text(report, encoding='utf-8')
    return report


if __name__ == '__main__':
    build()
