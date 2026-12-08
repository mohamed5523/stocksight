# Series grouping summary

Fitted on December 2021 and earlier (the training months of the first fold), so no later month shapes the groups. Features per series, scaled with StandardScaler: log_mean_level, cv, zero_share, seasonal_strength. The 5 iced coffee series had no sales by then and form the rule-based group "Limited history".

**Chosen k = 2**: the highest silhouette among the k values whose mean seed ARI and mean subsample ARI are both at least 0.8.

| k | silhouette | seed ARI mean | seed ARI min | subsample ARI mean | subsample ARI min | smallest group |
|---|---|---|---|---|---|---|
| 2 | 0.706 | 1.000 | 1.000 | 1.000 | 1.000 | 5 |
| 3 | 0.609 | 0.820 | 0.665 | 0.947 | 0.729 | 5 |
| 4 | 0.500 | 0.829 | 0.491 | 0.856 | 0.461 | 2 |
| 5 | 0.451 | 0.766 | 0.393 | 0.709 | 0.400 | 2 |
| 6 | 0.394 | 0.707 | 0.463 | 0.783 | 0.495 | 1 |

Each profile value is the median over the series of the group.

| Group | Series | Mean units per month | Variability (CV) | Share of zero months | Seasonal strength | Members |
|---|---|---|---|---|---|---|
| Fast movers with a strong yearly pattern | 20 | 504.9 | 0.15 | 0.00 | 0.88 | S1-I1, S1-I2, S1-I3, S1-I4, S2-I1, S2-I2, S2-I3, S2-I4, S3-I1, S3-I2, S3-I3, S3-I4, S4-I1, S4-I2, S4-I3, S4-I4, S5-I1, S5-I2, S5-I3, S5-I4 |
| Slow movers with a strong yearly pattern and months with zero sales | 5 | 2.4 | 0.85 | 0.22 | 0.68 | S1-I5, S2-I5, S3-I5, S4-I5, S5-I5 |
| Limited history | 5 | no sales before July 2022 | - | - | - | S1-I6, S2-I6, S3-I6, S4-I6, S5-I6 |
