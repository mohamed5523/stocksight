# NileMart demand forecast, January 2024 to June 2024

For the inventory planner. 30 store-item series (5 stores x 6 items), monthly units. The sales data is synthetic.

## What to do

1. **Order from the forecast in `forecast_future.csv`.** It gives, for every store and item, the expected units per month
   and an 80% range. Holt-Winters is used for 25 series; the 5 iced coffee series have only 18 months of
   sales, so they use last year's same month (marked `limited_history`).
2. **Use the range for safety stock.** On the past test windows the real sales fell inside the 80% range in
   81.5% of months, and in 73.9% on the final check. For the fast movers,
   order the point forecast and hold safety stock up to the upper bound where running out costs more than holding
   extra stock. For umbrellas the whole range is small (the highest upper bound is 10.57 units a month),
   so stocking to the upper bound costs little.
3. **Lean slightly upwards.** Over all series the forecasts were too low by 44.36 units per
   store-item-month on the final check (last year's copy: 51.93). Most
   of it comes from iced coffee (point 4); on the fast movers the bias was -26.22 units (last year's copy:
   -37.55) and on umbrellas -0.02.
4. **Review iced coffee by hand.** Copying last year under-forecast it by
   161.23 units a month on the final check; the months it copied were its first six months on sale.

## How good is it

The method was chosen on three past test windows (January 2022 to June 2023) and then checked once on
July to December 2023, which was not used to choose it. On that final check Holt-Winters has a mean absolute
error of 70.32 units against 73.39 for copying last year (seasonal naive): **4.2% lower**.

| Method | Past windows: error vs last year's copy (1 = same) | Past windows: bias | Past windows: 80% range hit | Final check: MAE | Final check: bias | Final check: 80% range hit |
|---|---|---|---|---|---|---|
| seasonal naive | 1.000 | -23.06 | 76.0% | 73.39 | -51.93 | 73.9% |
| naive | 1.596 | -14.52 | 75.8% | 104.48 | 16.53 | 76.7% |
| Holt-Winters (champion) | 0.882 | -11.60 | 81.5% | 70.32 | -44.36 | 73.9% |
| LightGBM | 0.956 | -5.80 | 77.1% | 69.06 | -37.75 | 76.1% |
| SARIMA (6 series) | 1.041 | -7.96 | 72.2% | 26.09 | -14.16 | 88.9% |

The error score is the geometric mean over full-history series of each method's MAE divided by the MAE of last year's
copy (below 1 is better). Bias is forecast minus actual in units (negative means too low). SARIMA was fitted on 6
representative series only. LightGBM did slightly better than Holt-Winters on the final check, but the champion was fixed before that check and is not changed afterwards.

- **Fast movers with a strong yearly pattern:** Holt-Winters MAE 63.85 against 68.40 for last year's copy, interval coverage 75.0%.
- **Slow movers with a strong yearly pattern and months with zero sales:** Holt-Winters MAE 1.07 against 1.33 for last year's copy, interval coverage 90.0%.

![Forecast with the 80% range for three example series](../figures/fan_chart.png)

## Limitations

- The data is generated, with no prices, promotions, holidays or weather, so the results show the method, not real
  NileMart performance, and sudden demand shocks cannot be foreseen.
- Three past test windows give few errors per series. The range held the real sales in 73.9% of
  months on the final check, below the 80% target, so it is somewhat too narrow. The rule
  for the range was revised after that check had been seen during development, so it is not a fully independent test.
- Series with less than 24 months of sales (iced coffee) fall back to last year's copy and are less reliable.
- The forecasts for stores and items are made separately and are not forced to add up to a chain total.
