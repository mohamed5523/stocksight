import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config import HOLDOUT, HORIZON, N_FOLDS


def check_folds(fold_table):
    """Fails if a fold trains on its own test months, two test windows overlap, or a fold reaches the holdout."""
    for row in fold_table.itertuples():
        assert row.train_end < row.test_start, f'fold {row.fold}: training reaches the test window'
    starts, ends = fold_table['test_start'].to_numpy(), fold_table['test_end'].to_numpy()
    assert (starts[1:] > ends[:-1]).all(), 'two test windows overlap'
    assert fold_table['test_end'].max() < HOLDOUT.min(), 'a fold overlaps the final holdout'


def make_folds(dev_months):
    rows = []
    splitter = TimeSeriesSplit(n_splits=N_FOLDS, test_size=HORIZON)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(dev_months), 1):
        test_months = dev_months[test_idx]
        rows.append({'fold': fold, 'train_start': dev_months[0], 'train_end': dev_months[train_idx[-1]],
                     'train_months': len(train_idx), 'test_start': test_months.min(), 'test_end': test_months.max()})
    fold_table = pd.DataFrame(rows)
    check_folds(fold_table)
    return fold_table
