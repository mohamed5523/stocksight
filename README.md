# StockSight Demand Forecaster

A leakage-safe, backtested 6-month demand forecast with 80% prediction intervals for every store-item series
of NileMart (5 stores x 6 items = 30 series). The sales data is synthetic and made by a seeded generator.

- Forecast file: [`outputs/forecast_future.csv`](outputs/forecast_future.csv) (January to June 2024)
- Report for the inventory planner: [`report/forecast_report.pdf`](report/forecast_report.pdf)
  (Markdown version: [`report/forecast_report.md`](report/forecast_report.md))
- Main tables: [`backtest_metrics.csv`](outputs/backtest_metrics.csv),
  [`interval_evaluation.csv`](outputs/interval_evaluation.csv), [`holdout_results.csv`](outputs/holdout_results.csv),
  [`grouping_summary.md`](outputs/grouping_summary.md)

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

**Interval rule (first version).** Empirical intervals come from quantiles of scaled backtest errors, each fold's
interval built from the other folds' errors so that no error is used to build its own interval. The pooling level (all
errors of a method, per horizon step or per series group) whose overall backtest coverage is closest to 80% is kept.
SARIMA intervals come from statsmodels. This rule was changed after a first full run; see
[Changes after the holdout had been seen](#changes-after-the-holdout-had-been-seen).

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

`outputs/monthly_sales.csv`: one row per month start (60 rows), one column per series `store-item` (30 columns), units
summed per month; empty before an item's launch.

`outputs/forecast_future.csv`: `series`, `store`, `item`, `item_name`, `group`, `month`, `forecast` (point forecast,
units), `lower_80` and `upper_80` (80% interval), `method_used`, `limited_history` (fewer than 24 months of history),
`history_months`.

`outputs/backtest_metrics.csv`: `level` (series, group or all), `method`, `fold` (1, 2, 3 or all), `group`, `series`,
`status`, `used_method`, `limited_history`, `n_series`, `n_months`, `mae`, `smape`, `bias`, `mape`,
`mae_ratio_snaive`. `outputs/holdout_results.csv` has the same columns plus `role` (champion or baseline),
`coverage` and `mean_width`. `outputs/interval_evaluation.csv`: `period` (backtest or holdout), `level` (all, group
or horizon), `method`, `n_forecasts`, `coverage`, `mean_width`, `width_vs_actual` (mean width / mean actual), `group`,
`h`, `interval_source`.

### Monthly table and completeness check

The daily rows are resampled to month start with a sum per series, which gives 60 months x 30 series. Before the table is
used, every month whose number of days with sales rows differs from the days in that month is listed in
`outputs/completeness_check.csv` with a decision:

| Status | Rows | Decision |
|---|---|---|
| before launch | 210 (iced coffee, 5 stores x 42 months) | left empty: the item was not sold yet |
| days missing | 5 (store S4, March 2021, 24 of 31 days) | the month total is scaled up by 31 / 24, using that month's own daily average |

## How to run

Python 3.13.18. From the project folder:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/generate_data.py          # data/daily_sales.csv and figures/sample_series.png
python src/run_pipeline.py           # every file in outputs/, the other figures and report/forecast_report.md
python -m pytest tests               # leakage, metric and output tests (23 passed, 1 xfailed)
```

Optional:

```bash
# shows the leakage test failing on a deliberately leaky feature (see Leakage safety)
python -m pytest tests -k leaky --runxfail

# renders the report to PDF (needs pandoc and wkhtmltopdf, not Python packages)
cd report
pandoc forecast_report.md -s --embed-resources --resource-path=.:.. -c report.css --metadata pagetitle="NileMart demand forecast" -o forecast_report.html
wkhtmltopdf -s A4 -T 14mm -B 14mm -L 14mm -R 14mm --enable-local-file-access forecast_report.html forecast_report.pdf
```

The tests in `tests/test_leakage.py` and `tests/test_outputs.py` read the generated data and outputs, so run the two
scripts first.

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

## Folds and leakage safety

| Fold | Training months | Test months |
|---|---|---|
| 1 | 2019-01 to 2021-12 (36) | 2022-01 to 2022-06 |
| 2 | 2019-01 to 2022-06 (42) | 2022-07 to 2022-12 |
| 3 | 2019-01 to 2022-12 (48) | 2023-01 to 2023-06 |
| Holdout | 2019-01 to 2023-06 (54) | 2023-07 to 2023-12 |
| Future | 2019-01 to 2023-12 (60) | 2024-01 to 2024-06 |

The fold dates are saved in `outputs/fold_dates.csv`. `folds.check_folds` asserts that each fold's last training month
is before its first test month, that no two test windows overlap and that no fold reaches the holdout. Every backtest
run (`run_classical`, `run_lightgbm`) asserts again that the history ends before the forecast window, and LightGBM
asserts that no training row has a target month after the training end.

What was checked for every number (was it known on the last day of the training data?):

- **Lags and rolling means** are computed per series with `groupby('series').shift(k)` and
  `shift(1).rolling(w).mean()`, so the row of month m only sees months before m and never another series.
- **Scaling**: each series is divided by the mean of its 12 months before the origin, computed with `shift(1)`.
- **Groups**: features, `StandardScaler` and k-means are fitted on months up to 2021-12 only, before the first test month.
- **Fill values**: the only fill is the S4 closed week, filled from the same month's own daily average (March 2021, inside
  every training window).
- **Interval quantiles**: each window's interval uses only errors from months before its first month (see
  [Prediction intervals](#prediction-intervals)).
- **No shuffle**: there is no random split anywhere; the only random draws are the generator, the k-means seeds and the
  subsamples of series for the grouping stability check.

### Automated leakage test

`tests/test_leakage.py` runs on the real feature builder:

- For each fold origin and the holdout start, it adds 1,000 units to every target value from the origin onward and
  fails if any lag, rolling or scale feature of the origin rows changes (4 origins). A second test does the same for the
  full LightGBM supervised rows (all horizon steps, calendar and seasonal-lag features included).
- It fails if a fold trains on its own test months or reaches the holdout, and a test checks that an overlapping fold
  makes `check_folds` raise.
- A two-series check by hand (S1-I1 with 10, 20, 30, 40 and S2-I5 with 1, 2, 3, 4) confirms that the first month of the
  second series gets no lag from the first series and that the rolling means stay inside each series.

To prove the test can fail, the same check is run on a deliberately leaky feature builder (`leaky=True`: rolling means
without the shift). `test_the_check_catches_an_unshifted_rolling_mean` asserts that exactly the three rolling means are
caught, and `test_leaky_feature_fails_the_leakage_test` is marked `xfail(strict=True)`. Run without the mark it fails:

```text
$ python -m pytest tests -k leaky --runxfail
FAILED tests/test_leakage.py::test_leaky_feature_fails_the_leakage_test
E       AssertionError: assert ['roll_mean_3...roll_mean_12'] == []
E         Left contains 3 more items, first extra item: 'roll_mean_3'
1 failed, 23 deselected
```

### Hand check

`outputs/hand_check.csv` recalculates by hand one lag, one shifted rolling mean and the MAE and bias of one series and
fold (S1-I1, fold 1, origin 2022-01), and the pipeline asserts they match:

| Quantity | By hand | Pipeline |
|---|---|---|
| lag_1 at the origin (December 2021 units) | 1052.00 | 1052.00 |
| roll_mean_3 at the origin (mean of October to December 2021: 1001, 1087, 1052) | 1046.67 | 1046.67 |
| Holt-Winters MAE, fold 1 | 73.87 | 73.87 |
| Holt-Winters bias, fold 1 | 1.93 | 1.93 |

The six actuals of that window are 1039, 1067, 1211, 1164, 1224, 1024 and the forecasts 1092.81, 1114.00, 1170.98,
1092.07, 1120.13, 1150.59 (`outputs/backtest_forecasts.csv`). `tests/test_metrics.py` checks the sign of bias on a tiny
array (actuals 10, 10 and forecasts 12, 14 give +3) and how each metric behaves when actuals are zero.

## Series grouping

Features per series (months up to 2021-12): log10 of the mean monthly units, coefficient of variation, share of zero
months and strength of the yearly season (1 - residual variance / variance of season + residual, from
`seasonal_decompose`). They are scaled with `StandardScaler`. For k = 2 to 6 the silhouette is computed, and stability is
checked with 10 k-means seeds and 20 subsamples of 80% of the series (adjusted Rand index against the full fit).

| k | silhouette | seed ARI mean | subsample ARI mean | smallest group |
|---|---|---|---|---|
| 2 | 0.706 | 1.000 | 1.000 | 5 |
| 3 | 0.609 | 0.820 | 0.947 | 5 |
| 4 | 0.500 | 0.829 | 0.856 | 2 |
| 5 | 0.451 | 0.766 | 0.709 | 2 |
| 6 | 0.394 | 0.707 | 0.783 | 1 |

Rule: the highest silhouette among the k whose mean seed ARI and mean subsample ARI are both at least 0.8. That gives
**k = 2**. k = 3 is also stable but has a lower silhouette. Profiles (median over the series of each group):

| Group | Series | Mean units per month | CV | Share of zero months | Seasonal strength |
|---|---|---|---|---|---|
| Fast movers with a strong yearly pattern | 20 (items I1 to I4) | 504.9 | 0.15 | 0.00 | 0.88 |
| Slow movers with a strong yearly pattern and months with zero sales | 5 (umbrellas) | 2.4 | 0.85 | 0.22 | 0.68 |
| Limited history (rule-based) | 5 (iced coffee) | no sales before July 2022 | - | - | - |

The iced coffee series had no sales in the fitting months, so they cannot be clustered and form a rule-based group.
Results are reported for all three groups. Full details: `outputs/grouping_summary.md`, `group_k_selection.csv`,
`group_profiles.csv` and `series_groups.csv`.

## Methods

All methods run on the same 3 folds and the same 30 series (SARIMA on 6), from each fold's training data only.

- **Naive**: the last training month repeated for 6 months.
- **Seasonal naive** (season 12): the same month one year earlier. This is the planner's current method.
- **Holt-Winters** (`ExponentialSmoothing`): additive damped trend, yearly season, parameters estimated by statsmodels.
  For every series and fold both an additive and a multiplicative season are fitted and the lower AICc is kept;
  multiplicative needs every month above zero, so the umbrellas get additive only. A test on the 60 fits where both
  are possible (`outputs/holt_winters_seasonal_comparison.csv`) gives a geometric-mean MAE ratio of 0.840 for additive
  only, 0.842 for multiplicative only and 0.845 for the AICc choice: the three are within 1% of each other, so neither
  form is clearly better and the AICc choice was kept as planned (it picked additive 39 times and multiplicative 36 times in
  the backtest).
- **SARIMA** (`SARIMAX`) on 6 series, the 3 closest to each group centre: S2-I3, S3-I4, S5-I1 (fast movers) and S1-I5,
  S2-I5, S5-I5 (umbrellas). The iced coffee series have too little history for SARIMA in every fold. On each fold's
  training data only: d and D are chosen with the ADF test (5% level), trying the seasonal difference first when the
  seasonal strength is at least 0.3, in the order (d, D) = (0, 1), (1, 1), (0, 0), (1, 0); p and q (up to 2) are
  shortlisted from the significant PACF and ACF lags of the differenced series and P and Q from lag 12 (both 0 and 1
  stay in the shortlist when the differenced series is too short to read lag 12); the order with
  the lowest AIC among the converged fits is kept; the residuals get a Ljung-Box test at lag 12. The ACF and PACF of
  fold 3 are in `figures/sarima_acf_pacf.png` and every choice is in `outputs/model_fit_details.csv`. Most fits chose
  d = 0, D = 1. The Ljung-Box test passes (p > 0.05) for 16 of the 18 backtest fits; it fails for S5-I5 in folds 2 and 3
  (p = 0.037 and 0.004), so some autocorrelation is left in that umbrella series. Its forecasts are still scored. All 6
  holdout fits pass.
- **LightGBM** (`LGBMRegressor`, 300 trees, learning rate 0.05, 15 leaves, `deterministic=True`, seed 42): one direct
  model for all 30 series and all 6 steps. Each row is a series, an origin month and a step h = 1 to 6. Features: h,
  the calendar month of the target month, store and item (categorical), lags 1 to 12, rolling means over 3, 6 and 12
  months (shifted by one month) and the same month one year before the target (lag 13 - h). All are divided by the
  series' mean of its 12 months before the origin, so big and small series share one model. Training rows are the rows
  whose target month is at or before the training end.
  Target choice (`outputs/lightgbm_target_comparison.csv`): the mean scaled bias is 0.003 for the level target and
  0.002 for the year-over-year change target (seasonal naive: -0.029). By the plan's rule the year-over-year target is
  kept. The level target had a slightly lower MAE ratio (0.940 against 0.956), so the choice between the two is close.

How often each method fell back or could not be scored (`outputs/scoring_status_counts.csv`, series per fold): in
fold 1 the 5 iced coffee series are `not launched`, in fold 2 they are `not forecastable` (no history at the origin),
and in fold 3 they have 6 months of history, so every method uses naive (`fallback` for seasonal naive, Holt-Winters
and LightGBM). No fit failed to converge in a way that forced a fallback: whenever a Holt-Winters or SARIMA option did not
converge, another option did and was used (see [Warnings](#warnings)).

## Metrics

Definitions (`src/metrics.py`), with A the actual and F the forecast, both in units, over n months:

| Metric | Definition | Notes |
|---|---|---|
| MAE | mean of abs(F - A) | in units; the main error measure |
| bias | mean of (F - A) | **positive means over-forecast**, negative means under-forecast |
| sMAPE | mean of 200 x abs(F - A) / (abs(A) + abs(F)), in % | a month with A = F = 0 counts as 0% |
| MAPE | mean of 100 x abs(F - A) / abs(A), in % | **only reported when every actual is above zero**, empty otherwise |
| MAE ratio to seasonal naive | MAE of the method / MAE of seasonal naive on the same series, months and fold | below 1 beats seasonal naive |
| Champion score | geometric mean over the full-history series of the per-series MAE ratio (folds pooled) | scale-free, so a big series does not dominate |
| Coverage | share of months with lower <= A <= upper | target 80% |
| Mean width | mean of (upper - lower), in units | `width_vs_actual` divides it by the mean actual |

For group and all rows the errors are pooled over the series and months of that row, and the MAE ratio is the pooled MAE
divided by the pooled seasonal naive MAE on the same series.

**Which metric to trust where.** MAE and bias in units answer the planner's question (how many units off, and in which
direction), so bias is shown next to every error figure. Across series MAE is dominated by the big series, so methods
are compared with the MAE ratio to seasonal naive and the champion with its geometric mean. Percentage metrics mislead on
the umbrellas: a zero month with any forecast above zero costs 200% in sMAPE, and MAPE cannot be computed. On the
holdout Holt-Winters beats seasonal naive on the umbrellas in units (MAE 1.07 against 1.33) but looks worse in sMAPE
(87.30% against 73.80%), because seasonal naive copies exact zeros. The same pulls the pooled sMAPE: over all series
on the backtest Holt-Winters has a lower MAE (46.76 against 54.62) but a higher sMAPE (24.25% against 22.34%). For the
fast movers sMAPE and MAPE agree with MAE and can be used.

## Results

### Backtest by method and fold (all series)

| Method | Fold 1 MAE / bias / ratio | Fold 2 MAE / bias / ratio | Fold 3 MAE / bias / ratio | All folds MAE / bias / ratio | Champion score |
|---|---|---|---|---|---|
| naive | 88.91 / -25.42 / 1.784 | 93.18 / 16.79 / 2.059 | 102.04 / -31.52 / 1.537 | 95.17 / -14.52 / 1.742 | 1.596 |
| seasonal naive | 49.83 / -9.33 / 1.000 | 45.26 / -20.93 / 1.000 | 66.41 / -36.27 / 1.000 | 54.62 / -23.06 / 1.000 | 1.000 |
| **Holt-Winters** | 43.86 / 3.18 / 0.880 | 38.23 / -13.34 / 0.845 | 56.28 / -22.46 / 0.848 | 46.76 / -11.60 / 0.856 | **0.882** |
| LightGBM | 52.17 / 8.95 / 1.047 | 40.91 / -6.20 / 0.904 | 56.62 / -17.77 / 0.853 | 50.32 / -5.80 / 0.921 | 0.956 |
| SARIMA (6 series) | 33.65 / 4.89 / 1.205 | 29.91 / -20.12 / 1.161 | 27.16 / -8.64 / 0.940 | 30.24 / -7.96 / 1.099 | 1.041 |

MAE and bias in units per store-item-month, ratio = MAE ratio to seasonal naive on the same series. Folds 1 and 2 cover
25 series (iced coffee not yet forecastable), fold 3 covers 30. **Holt-Winters is the champion** (score 0.882 against
0.956 for LightGBM, `outputs/champion_selection.csv`). It beats seasonal naive in every fold; its worst fold relative
to seasonal naive is fold 1 (0.880) and its worst fold in units is fold 3 (MAE 56.28, bias -22.46). Fold 3 is the
hardest fold for every method that forecasts all series (it is also the first fold with iced coffee), and every
method under-forecasts it. Naive loses to seasonal naive in every fold.
LightGBM loses to seasonal naive in fold 1 (1.047). SARIMA loses to seasonal naive on its 6 series overall (1.099,
score 1.041) and only beats it in fold 3.

### Backtest by group (folds pooled)

| Group | Method | MAE | bias | sMAPE | MAE ratio |
|---|---|---|---|---|---|
| Fast movers (20 series) | seasonal naive | 61.77 | -22.23 | 10.55 | 1.000 |
| | naive | 115.65 | -10.84 | 19.08 | 1.872 |
| | Holt-Winters | 51.27 | -6.99 | 8.71 | 0.830 |
| | LightGBM | 55.98 | 0.76 | 9.40 | 0.906 |
| | SARIMA (3 series) | 59.22 | -15.82 | 11.58 | 1.102 |
| Umbrellas (5 series) | seasonal naive | 1.38 | 0.24 | 67.29 | 1.000 |
| | naive | 2.16 | 0.24 | 101.55 | 1.565 |
| | Holt-Winters | 1.46 | 0.40 | 84.85 | 1.063 |
| | LightGBM | 1.63 | 0.32 | 89.86 | 1.180 |
| | SARIMA (3 series) | 1.26 | -0.09 | 78.56 | 0.970 |
| Limited history (5 series, fold 3) | every method (naive fallback) | 128.50 | -102.90 | 28.98 | 1.000 |

Holt-Winters works best on the fast movers. On the umbrellas it **loses** to seasonal naive on the backtest (1.063),
and so does LightGBM; only SARIMA (on 3 umbrellas) is slightly better. The plan asked for one champion, so Holt-Winters
is used for every full-history series; the umbrella result is a reason to watch those series (see Limitations).

### Holdout (opened once, July to December 2023)

`outputs/holdout_results.csv` (champion and seasonal naive) and `outputs/holdout_all_methods.csv` (every method):

| Rows | Method | MAE | bias | sMAPE | MAE ratio | 80% coverage | Mean width |
|---|---|---|---|---|---|---|---|
| All 30 series | seasonal naive | 73.39 | -51.93 | 25.38 | 1.000 | 73.9% | 166.75 |
| All 30 series | **Holt-Winters (champion)** | **70.32** | **-44.36** | 26.73 | **0.958** | 73.9% | 153.10 |
| Fast movers | seasonal naive | 68.40 | -37.55 | 10.86 | 1.000 | 77.5% | 199.46 |
| Fast movers | Holt-Winters | 63.85 | -26.22 | 9.52 | 0.933 | 75.0% | 179.06 |
| Umbrellas | seasonal naive | 1.33 | -0.13 | 73.80 | 1.000 | 80.0% | 4.65 |
| Umbrellas | Holt-Winters | 1.07 | -0.02 | 87.30 | 0.801 | 90.0% | 4.34 |
| Limited history | both (seasonal naive) | 165.43 | -161.23 | 35.03 | 1.000 | 53.3% | 198.00 |

The champion's MAE on the holdout is **4.2% lower** than seasonal naive (ratio 0.958), and it **under-forecasts** (bias
-44.36 units per store-item-month). Most of that bias comes from iced coffee: with 12 months of history it falls back to
seasonal naive, which copies its first six months on sale. The other methods on the holdout: naive 104.48 (ratio 1.424),
LightGBM 69.06 (0.941), SARIMA on its 6 series 26.09 (1.050). LightGBM did slightly better than Holt-Winters on the
holdout, but the champion was fixed on the backtest and is not changed after the holdout.

### Future forecast

The champion is refitted on all 60 months and forecasts 2024-01 to 2024-06 for the 25 full-history series; the 5 iced
coffee series (18 months) use seasonal naive by the short-history rule and are flagged `limited_history = True`. The
file has 180 rows (30 series x 6 months) with the point forecast, the 80% bounds, the method used and the flag.

## Prediction intervals

**How they are built.** For Holt-Winters, seasonal naive, naive and LightGBM, the scaled residual of each past forecast
is r = (actual - forecast) / scale, where scale is the series' mean of the 12 months before the origin. The interval is
forecast + q10 x scale to forecast + q90 x scale, cut at zero, where q10 and q90 are the 10% and 90% quantiles of r in
the chosen pool. A fallback row uses the errors of the method it fell back to. SARIMA intervals come from statsmodels
(`get_forecast(...).summary_frame(alpha=0.2)`).

**Which errors.** Each forecast window only uses errors from months before its first month: fold 1 uses a calibration
window (July to December 2021, forecast from data up to June 2021, so it lies inside fold 1's training data), fold 2
uses the calibration window and fold 1, fold 3 the calibration window and folds 1 and 2, the holdout the calibration
window and all three folds, and the future forecast all of these plus the holdout. No error is ever used to build its
own interval, so there is no in-sample quantile problem. The calibration forecasts are in
`outputs/calibration_forecasts.csv`; they are only used for intervals, never for metrics or the champion.

**Pooling level.** There are only 6 errors per series per fold, too few for per-series quantiles, so errors are pooled.
Three pools were compared on the 3 folds (`outputs/interval_pooling_choice.csv`), with coverage measured for every
method and group:

| Pool | Overall coverage | Mean gap to 80% (method x group) | Worst method x group | Fast movers | Umbrellas | Limited history |
|---|---|---|---|---|---|---|
| all errors of a method | 79.5% | 0.201 | 24.4% | 91.5% | 31.1% | 80.0% |
| per horizon step | 79.2% | 0.241 | 26.7% | 90.1% | 31.1% | 93.3% |
| **per series group** | 77.6% | **0.039** | 54.4% | 79.1% | 70.8% | 80.0% |

A single pool per method looks right overall (79.5%) only because the fast movers are over-covered and the umbrellas
badly under-covered: the umbrellas' scaled errors are much larger than the fast movers'. Pooling per group keeps every
group near 80%, so it is kept.

**Horizon.** `outputs/residual_spread_by_horizon.csv` shows the scaled 10%-90% spread per step. For Holt-Winters it is
0.529 at step 1 and between 0.365 and 0.492 at steps 2 to 6; seasonal naive and LightGBM are also flat (0.374 to 0.490
and 0.399 to 0.534). Only naive widens clearly with the horizon (0.446 at step 1, 1.329 at step 6), as expected for a
method that repeats one month. Pooling per step was tested and was worse (table above), so the intervals do not widen
by step.

**Coverage and width** (`outputs/interval_evaluation.csv`, by method, group and step for both periods):

| Method | Backtest coverage | Backtest mean width | Holdout coverage | Holdout mean width |
|---|---|---|---|---|
| seasonal naive | 76.0% | 161.28 | 73.9% | 166.75 |
| naive | 75.8% | 341.19 | 76.7% | 345.16 |
| **Holt-Winters** | **81.5%** | **161.10** | **73.9%** | **153.10** |
| LightGBM | 77.1% | 169.41 | 76.1% | 162.92 |
| SARIMA (6 series, statsmodels) | 72.2% | 76.65 | 88.9% | 75.60 |

Width is in units; for Holt-Winters it is 32.3% of the mean actual on the backtest and 28.4% on the holdout. The
champion's coverage is close to 80% on the backtest (fast movers 82.2%, umbrellas 78.9%, limited history 80.0%) but
**falls short on the holdout at 73.9%** (fast movers 75.0%, umbrellas 90.0%, iced coffee 53.3%). By step on the holdout
it is 73.3% for steps 1 to 3, 80.0% at step 4, 86.7% at step 5 and 56.7% at step 6. On the holdout the champion under-forecast
more than on the backtest (bias -44.36 against -11.60), so intervals built from the smaller past errors were too narrow. The
SARIMA intervals under-cover on the backtest (72.2%; 59.3% on its fast-mover series) because they assume the fitted
model is right. Every lower bound is at or below its upper bound, and the coverage is recomputed from the forecast files
on the correct months in `tests/test_outputs.py`.

## Holdout discipline

No code path uses the holdout months before section 8 of `run_pipeline.py`: the folds, groups, model choices, LightGBM
target, champion, interval pooling and interval quantiles are all decided from data up to 2023-06. The holdout is then
scored once for every method, and the future forecast uses the holdout errors only for its own interval.

### Changes after the holdout had been seen

The full pipeline runs every section in one go, so the holdout numbers were printed during development runs. After the
first full run three things were changed:

1. **Interval pooling judged per group.** The first rule (overall coverage closest to 80%) picked one pool for all
   errors, which left the umbrellas at about 31% coverage on the backtest. The rule now judges coverage for every method
   and group.
2. **Interval errors only from before the origin.** The first version built each fold's interval from the other folds,
   so fold 1 used errors from 2022 and 2023, which were not known at its origin. This is now the calibration window plus
   earlier folds only.
3. **Fits that did not converge are dropped.** The plan's rule for fits that cannot be made was not implemented for
   convergence: a Holt-Winters or SARIMA option whose optimiser did not converge could still be chosen. Such options are
   now skipped, and a window with no converged option falls back (none did).

What changed in the results: the interval numbers on the backtest and holdout, the SARIMA holdout result (S5-I1 now uses
a converged (1, 0, 0) order; SARIMA's holdout MAE moved from 22.79 to 26.09) and the 2024 Holt-Winters forecast of
S5-I3 (additive instead of a multiplicative fit that had not converged). The champion, every backtest point forecast of
Holt-Winters, seasonal naive, naive and LightGBM, and the holdout MAE and bias of the champion and seasonal naive are
unchanged. Following the brief, the **holdout interval coverage and the SARIMA holdout figures are therefore not a fully
clean test**; the champion's holdout MAE gain and bias still are.

## Warnings

The pipeline prints no warnings. Warnings raised while fitting are caught per fit and written to
`outputs/fit_warnings.csv` with the series, fold, the exact option or order and whether that option was the one used:

| Method | Warning | Fits | In the model used |
|---|---|---|---|
| Holt-Winters | ConvergenceWarning: optimisation failed to converge | 7 | 0 |
| Holt-Winters multiplicative only (add/mul comparison) | ConvergenceWarning | 2 | 2 |
| SARIMA | ConvergenceWarning: maximum likelihood optimisation failed to converge | 5 | 0 |
| SARIMA | EstimationWarning: too few observations to estimate starting parameters for seasonal ARMA | 36 | 3 |
| SARIMA | EstimationWarning: non-invertible starting seasonal MA parameters, zeros used | 8 | 3 |
| SARIMA | EstimationWarning: non-invertible starting MA parameters, zeros used | 4 | 1 |

Why they are accepted:

- **ConvergenceWarning**: options that did not converge are never used for a forecast (rule 3 above). The 2 in the
  table are the forced multiplicative-only fits of S3-I4 in folds 2 and 3, which exist only for the additive against
  multiplicative comparison; they are kept so that both variants cover the same fits, and they barely move its result.
- **EstimationWarning**: these only concern the starting values of the optimiser. With 30 to 54 months statsmodels
  cannot estimate seasonal ARMA starting values, or the first estimate is non-invertible, so it starts from zeros; the
  fit itself then converges (no ConvergenceWarning for the 7 fits used). The fits are judged by AIC, the Ljung-Box test
  and their backtest errors like every other fit.

## AI review log

An AI assistant was used as a reviewer and for drafting small parts. Only column names, function code and synthetic
samples were shared with it. Every suggestion below was checked before it went into the repository.

| # | What the assistant drafted or suggested | What I checked and how | What I changed |
|---|---|---|---|
| 1 | Draft of the generator's rate function | Plotted the sample series and read the first months: the 3-month launch build-up was applied to every item, so January to March 2019 were too low for items sold from the start; the run also printed pandas deprecation warnings for `dayofyear` and `dayofweek` | The build-up only applies to items launched after the start; `day_of_year` and `day_of_week` are used |
| 2 | Review of `add_history_features`: lags and rolling means must be computed per series and shifted, or the stacked table leaks across series and into the current month | Wrote the origin test (add 1,000 from the origin on, compare the origin features at 4 origins) and the two-series hand test, and ran both on a version without the shift | Kept the per-series `groupby('series')` with `shift(1)`; the unshifted version stays as `leaky=True` to show the test fails |
| 3 | Draft of `metrics.py` | Tiny arrays in `tests/test_metrics.py`: bias sign (actuals 10, 10, forecasts 12, 14 give +3), sMAPE with zero actuals, MAPE with a zero actual, coverage on the bounds | Kept as drafted; the tests stay in the repository |
| 4 | A yearly growth feature for the grouping | Printed the feature per series: for the umbrellas (a few units a month) it was mostly noise | Removed it; the grouping uses level, CV, zero share and seasonal strength |
| 5 | The ADF order d = 0, 1 then D = 0, 1 for SARIMA | Checked the chosen orders: on strongly seasonal series ADF already rejected at d = D = 0, so no seasonal difference was taken and those fits forecast poorly on the backtest | The seasonal difference is tried first when the seasonal strength is at least 0.3; the ACF/PACF plot and the Ljung-Box results are saved |
| 6 | Draft of the LightGBM target comparison | Read it line by line: it had a dead `if False` branch and was hard to follow; recomputed the scaled bias of both targets on the same forecasts | Rewrote it; both targets run on the same folds and the year-over-year target is kept by the written rule |
| 7 | Draft of the pooling choice: the pool whose overall backtest coverage is closest to 80% (the first interval rule) | Broke the coverage down by group: about 91% on the fast movers and 31% on the umbrellas | Coverage is judged per method and group and the group pool is kept (disclosed above as a change after the holdout) |
| 8 | Draft of the backtest intervals: each fold built from the other folds' errors | Asked for every quantile whether it was known at the fold's origin: for fold 1 it was not | Added the calibration window; each window uses only earlier errors (disclosed above) |
| 9 | The fit wrapper recorded statsmodels warnings without acting on them | Read `fit_warnings.csv` per option: two fits that were used (a Holt-Winters 2024 fit and a SARIMA holdout fit) had not converged | Options that do not converge are skipped; the remaining warnings are listed and justified above |
| 10 | Draft of the fan chart | Checked title, axis labels, units, legend and the interval level against the brief, and the plotted bounds against the CSV | Removed a repeated "limited history" in a panel title and used readable method names |
| 11 | Draft of the report and grouping summary text | Checked every sentence and number against the CSV files | Made a hard-coded sentence about LightGBM depend on the holdout file, and renamed a column "Median units per month" that held the median of the series' mean monthly units |

## Runtime and hardware

Measured on a 2-core Intel Xeon at 2.30 GHz with 7 GB RAM (Ubuntu 24.04, Python 3.13.18), from a fresh copy in a new
virtual environment:

| Command | Wall time |
|---|---|
| `python src/generate_data.py` | 2.8 s |
| `python src/run_pipeline.py` | 33.9 s (the script prints its own run time, 30.4 s) |
| `python -m pytest tests` | 3.1 s |

A profile of one run (`python -m cProfile -s cumtime src/run_pipeline.py`) shows that the Holt-Winters fits take the
most time in total (285 calls, about half of the profiled time), and that the SARIMA order search is the most
expensive per series (24 searches, about 0.35 s each against about 0.1 s per Holt-Winters call). SARIMA is therefore
limited to the 6 stated series.

## Reproducibility

- Seeds: the generator uses `default_rng(42)`, k-means `random_state` 42 (seeds 0 to 9 for the stability check),
  LightGBM `random_state=42` with `deterministic=True` and `force_row_wise=True`.
- `requirements.txt` pins every package (pip freeze). Main versions: pandas 3.1.2, numpy 2.5.5, statsmodels 0.15.0,
  scikit-learn 1.9.1, lightgbm 4.7.0, matplotlib 3.11.2, scipy 1.18.1, pytest 9.2.0.
- Two runs from scratch in a new virtual environment (data, outputs and figures deleted in between) gave
  byte-identical files: the daily data, all 24 files in `outputs/`, the 3 figures and the report Markdown.

## Limitations

- The data is synthetic and has no prices, promotions, holidays or weather, so the results show the method and the
  workflow, not real retail performance, and demand shocks from those drivers can be neither explained nor forecast.
- 54 development months and 3 folds give noisy estimates and only 6 errors per series per fold, so the intervals are
  pooled per group and still under-cover on the holdout (73.9%).
- SARIMA is fitted on 6 representative series only, so its comparison covers fewer series than the other methods.
- Series with fewer than 24 months of history (iced coffee) fall back to simpler methods, and their forecasts and
  intervals are the least reliable (holdout coverage 53.3%).
- One champion is used for all series although seasonal naive was better on the umbrellas in the backtest.
- The groups come from 25 series and are exploratory; they describe patterns and do not prove that the groups are real.
- The holdout interval coverage and the SARIMA holdout figures are not a fully clean test (see above).
- The forecasts are not reconciled across stores and items (they do not add up to a forced chain total), and the
  project has no deployment or automation.

## Security and privacy

The data is synthetic. No secrets, keys or personal data are in the repository, and nothing sensitive was shared with the
AI assistant.
