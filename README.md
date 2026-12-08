# StockSight Demand Forecaster

A leakage-safe, backtested 6-month demand forecast with 80% prediction intervals for every store-item series
of NileMart (5 stores x 6 items = 30 series). The sales data is synthetic and made by a seeded generator.

## The problem

NileMart's inventory planner reorders every month and copies last year's numbers into a spreadsheet. She needs a
forecast of units sold for each of the 30 store-item series for the next 6 months, and a range she can plan around,
because overstock ties up cash and stockouts lose sales. There is no real sales file, so a seeded generator writes five
years of daily sales (2019-01-01 to 2023-12-31) with the traps of real retail data. The daily data is turned into monthly
series, several methods are compared with a time-based backtest, the 80% intervals are tested, and a forecast file and
a short report are delivered.

## The plan (written before modelling)

This section was committed before any model code (see the commit history). The constants are in `src/config.py`.

| Decision | Value |
|---|---|
| Forecast horizon | 6 months, monthly units per store-item series |
| Development data | 2019-01 to 2023-06 (the first 54 months) |
| Backtest | 3 expanding-window folds of 6 test months each on the development data (`TimeSeriesSplit(n_splits=3, test_size=6)`); every method uses the same folds and series |
| Final holdout | 2023-07 to 2023-12, locked: no model, feature, group, interval or tuning decision uses it; opened once after the champion rule is applied |
| Future forecast | 2024-01 to 2024-06, after refitting on all 60 months |
| Interval level | 80% (the 10% and 90% quantiles) |
| Groups | k-means on scaled per-series features, fitted on the training months of the first fold only (up to 2021-12) |
| SARIMA series | at least 6, the series closest to each group centre (the same number per group) |

**Short-history rule.** With fewer than 12 months of history a series is forecast with naive, with 12 to 23 months with
seasonal naive, and with 24 months or more with the method itself. Every row with less than 24 months of history has
`limited_history = True` in every output. A series with no history at the origin is listed as `not forecastable`,
and a series with no sales in the test window as `not launched`; both stay in the files with their status.

**Rule when a method cannot be fitted.** If a method cannot be fitted for a series and window (too little history, or
no fit that converges), that window is forecast with the fallback method from the short-history rule, scored with
status `fallback`, and counted in `outputs/scoring_status_counts.csv`.

**Champion rule.** Among the methods that forecast every series (naive, seasonal naive, Holt-Winters, LightGBM), the
champion has the lowest geometric mean, over the full-history series, of its MAE divided by the seasonal naive MAE on
the same series (errors pooled over the three folds). If a simpler method is within 2% of that score, the simpler one
wins (order: naive, seasonal naive, Holt-Winters, LightGBM). SARIMA runs on a sample of series, so it is compared on
those series but is not a candidate. The champion is then evaluated once on the holdout against seasonal naive.

**LightGBM target rule.** LightGBM is run with both targets (level and year-over-year change) on the development
folds; the target whose mean scaled bias is closer to zero is kept.

**Interval rule.** Empirical intervals come from quantiles of scaled backtest errors, each fold's
interval built from the other folds' errors so that no error is used to build its own interval. The pooling level (all
errors of a method, per horizon step or per series group) whose overall backtest coverage is closest to 80% is kept.
SARIMA intervals come from statsmodels.

## Data

### Generator

`python src/generate_data.py` writes `data/daily_sales.csv` (48,360 rows) and `figures/sample_series.png`. It uses
`numpy.random.default_rng(42)`, so every run writes the same values. The daily units are Poisson counts around a rate
of: base level x store scale x yearly trend x yearly season (cosine with a peak month) x weekday effect x a monthly
shock (lognormal, log-sd 0.07) x daily noise (gamma, mean 1, CV 0.15).

| Item | Name | Base units per day (S1) | Yearly growth | Yearly swing | Peak month | First sale |
|---|---|---|---|---|---|---|
| I1 | Rice 5 kg | 30 | 4% | 10% | March | 2019-01-01 |
| I2 | Bottled water 6-pack | 25 | 6% | 35% | July | 2019-01-01 |
| I3 | Black tea 250 g | 14 | 2% | 25% | January | 2019-01-01 |
| I4 | Laundry detergent 3 kg | 8 | 3% | 8% | October | 2019-01-01 |
| I5 | Umbrella | 0.09 | 0% | 95% | January | 2019-01-01 |
| I6 | Iced coffee can | 12 | 10% | 30% | July | 2022-07-01 (3-month build-up) |

Store scales: S1 1.00, S2 0.75, S3 1.35, S4 0.55, S5 0.90. Weekday effect (Monday to Sunday): 0.92, 0.92, 0.92, 0.95,
1.25, 1.15, 0.95, so Friday and Saturday sell most.

How the traps show up in the data:

- **Different volume levels**: mean monthly units go from 1.3 (S4 umbrella) to 1,374.1 (S3 rice).
- **Trend and yearly season**: for example S1 bottled water sells 9,458 units in 2019 and 12,517 in 2023, with a
  July peak every year (see the plot).
- **Weekly season**: the mean daily units are 19.70 on Fridays and 14.30 on Wednesdays.
- **Low-volume item with zero months**: the umbrella has 13, 17, 10, 25 and 13 zero months in S1 to S5 (out of 60).
- **Late launch**: iced coffee is first sold on 2022-07-01, so it has 18 months of history at the end of 2023.
- **Missing days**: store S4 has no rows from 2021-03-15 to 2021-03-21 (a closed week), to test the completeness check.

![Three sample series](figures/sample_series.png)

### Data dictionary

`data/daily_sales.csv` (generated, not committed)

| Column | Type | Meaning |
|---|---|---|
| date | date (YYYY-MM-DD) | sales day, 2019-01-01 to 2023-12-31 |
| store | text | store id, S1 to S5 |
| item | text | item id, I1 to I6 (names in the table above) |
| units | integer, 0 or more | units sold that day |

## Setup

Python 3.13.18. From the project folder:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/generate_data.py          # data/daily_sales.csv and figures/sample_series.png
```

## Folder layout

```text
stocksight/
├── README.md
├── requirements.txt          pinned versions (pip freeze)
├── src/
│   ├── config.py             paths, seed, generator settings and the plan
│   ├── generate_data.py      seeded daily data generator
│   ├── data_prep.py          monthly table and completeness check
│   ├── folds.py              fold design and date assertions
│   ├── grouping.py           series features, k-means, k selection, group profiles
│   ├── models.py             naive, seasonal naive, Holt-Winters, SARIMA and the short-history rule
│   ├── features.py           per-series lag, rolling and calendar features and LightGBM
│   ├── metrics.py            MAE, sMAPE, bias, MAPE, coverage
│   ├── intervals.py          empirical 80% intervals
│   ├── make_report.py        writes report/forecast_report.md from the output files
│   └── run_pipeline.py       runs everything in order (sections 1 to 10)
├── tests/                    test_leakage.py, test_metrics.py, test_outputs.py
├── outputs/                  CSV tables and the grouping summary
├── figures/                  sample_series.png, sarima_acf_pacf.png, fan_chart.png
├── report/                   forecast_report.md, forecast_report.pdf, report.css
└── data/                     daily_sales.csv (generated, ignored by Git)
```

`data/` (about 0.9 MB) is in `.gitignore` because one command regenerates it. The outputs (about 0.7 MB in all) and
figures are small, so they are committed and a reviewer can read the results without running anything.
