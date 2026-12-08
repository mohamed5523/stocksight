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

## Setup

Python 3.13.18. From the project folder:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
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
