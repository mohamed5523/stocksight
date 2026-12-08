import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

from config import (FAST_MOVER_UNITS, GROUP_K_RANGE, GROUP_SEEDS, GROUP_SUBSAMPLE_FRAC, GROUP_SUBSAMPLES,
                    MIN_MONTHS_MODEL, SEASON, SEASONAL_STRENGTH_MIN, SEED)

FEATURES = ['log_mean_level', 'cv', 'zero_share', 'seasonal_strength']


def seasonal_strength(values):
    parts = seasonal_decompose(values, model='additive', period=SEASON)
    resid = parts.resid.dropna()
    seasonal = parts.seasonal.loc[resid.index]
    return max(0.0, 1 - resid.var() / (seasonal + resid).var())


def series_features(monthly_fit):
    rows = {}
    for sid, values in monthly_fit.items():
        values = values.dropna()
        if len(values) < MIN_MONTHS_MODEL:
            continue
        rows[sid] = {'mean_monthly_units': values.mean(), 'log_mean_level': np.log10(values.mean() + 1),
                     'cv': values.std() / values.mean(), 'zero_share': (values == 0).mean(),
                     'seasonal_strength': seasonal_strength(values)}
    return pd.DataFrame(rows).T


def kmeans(X, k, seed=SEED, n_init=20):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)


def evaluate_k(X):
    rows = []
    rng = np.random.default_rng(SEED)
    for k in GROUP_K_RANGE:
        reference = kmeans(X, k).labels_
        seed_ari = [adjusted_rand_score(reference, kmeans(X, k, seed, n_init=1).labels_) for seed in GROUP_SEEDS]
        sub_ari = []
        for _ in range(GROUP_SUBSAMPLES):
            pick = np.sort(rng.choice(len(X), int(GROUP_SUBSAMPLE_FRAC * len(X)), replace=False))
            sub_ari.append(adjusted_rand_score(reference[pick], kmeans(X[pick], k).labels_))
        rows.append({'k': k, 'silhouette': silhouette_score(X, reference), 'seed_ari_mean': np.mean(seed_ari),
                     'seed_ari_min': np.min(seed_ari), 'subsample_ari_mean': np.mean(sub_ari),
                     'subsample_ari_min': np.min(sub_ari), 'smallest_group': np.bincount(reference).min()})
    return pd.DataFrame(rows).set_index('k')


def group_name(profile):
    speed = 'Fast movers' if profile['mean_monthly_units'] >= FAST_MOVER_UNITS else 'Slow movers'
    season = ('a strong yearly pattern' if profile['seasonal_strength'] >= 2 * SEASONAL_STRENGTH_MIN else
              'a mild yearly pattern' if profile['seasonal_strength'] >= SEASONAL_STRENGTH_MIN else 'a weak yearly pattern')
    zeros = ' and months with zero sales' if profile['zero_share'] > 0 else ''
    return f'{speed} with {season}{zeros}'


def fit_groups(features, k):
    scaler = StandardScaler().fit(features[FEATURES])
    X = scaler.transform(features[FEATURES])
    model = kmeans(X, k)
    # number the groups by volume, highest first, so the labels do not depend on the k-means seed
    order = features.groupby(model.labels_)['mean_monthly_units'].median().sort_values(ascending=False).index
    labels = pd.Series(model.labels_, index=features.index).map({old: new for new, old in enumerate(order, 1)})
    distance = pd.Series(np.min(model.transform(X), axis=1), index=features.index)
    return labels, distance, X


def profile_groups(features, labels):
    table = features.groupby(labels)[['mean_monthly_units', 'cv', 'zero_share', 'seasonal_strength']].median()
    table.insert(0, 'series', labels.value_counts().sort_index())
    table['members'] = [', '.join(sorted(labels.index[labels == g])) for g in table.index]
    table['name'] = [group_name(row) for _, row in table.iterrows()]
    table.index.name = 'group'
    return table
