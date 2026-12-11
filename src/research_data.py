"""Validated data access and reproducible engine-wise validation for research."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from data import COLUMNS, DATA_DIR, load_rul, load_split, add_train_rul, add_health_labels


def validate_trajectory(frame):
    if list(frame.columns[:26]) != COLUMNS:
        raise ValueError('Expected 26 C-MAPSS columns')
    if not np.isfinite(frame[COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite raw measurements')
    if frame.duplicated(['unit', 'cycle']).any():
        raise ValueError('Duplicate engine/cycle')
    for _, g in frame.groupby('unit'):
        cycles = np.sort(g.cycle.to_numpy())
        if not np.array_equal(cycles, np.arange(1, len(cycles)+1)):
            raise ValueError('Cycles must be consecutive integers starting at 1')
    units = np.sort(frame.unit.unique())
    if not np.array_equal(units, np.arange(1, len(units)+1)):
        raise ValueError('Unexpected unit IDs')


def integrity_report(data_dir=DATA_DIR):
    records = []
    for dataset in ['FD001', 'FD002', 'FD003', 'FD004']:
        for split in ['train', 'test']:
            f = load_split(dataset, split, data_dir)
            validate_trajectory(f)
            if split == 'test':
                rul = load_rul(dataset, data_dir)
                if (len(rul) != f.unit.nunique() or not (rul.rul_at_end >= 0).all()
                        or not np.isfinite(rul.rul_at_end).all()):
                    raise ValueError('Invalid endpoint RUL file')
            path = Path(data_dir) / f'{split}_{dataset}.txt'
            records.append(dict(dataset=dataset, split=split, rows=len(f), engines=f.unit.nunique(),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        path = Path(data_dir) / f'RUL_{dataset}.txt'
        records.append(dict(dataset=dataset, split='RUL', rows=len(load_rul(dataset, data_dir)),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return records


def engine_split(frame, seed=42, validation_fraction=.2):
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=validation_fraction,
                                  random_state=seed).split(frame, groups=frame.unit))
    train, valid = frame.iloc[a].copy(), frame.iloc[b].copy()
    assert set(train.unit).isdisjoint(valid.unit)
    return train, valid


def validation_prefixes(frame, seed=42):
    """One reproducible random observed prefix per engine (20%-90% of life).

    This is a synthetic inspection design, not the official censoring mechanism.
    Endpoint choices precede model fitting and are identical for all candidates.
    """
    rng = np.random.default_rng(seed)
    pieces = []
    for _, g in frame.groupby('unit', sort=True):
        g = g.sort_values('cycle')
        n = max(1, int(np.floor(len(g)*rng.uniform(.2, .9))))
        pieces.append(g.iloc[:n])
    return pd.concat(pieces).sort_values(['unit', 'cycle']).reset_index(drop=True)


def research_train(dataset='FD001'):
    raw = load_split(dataset)
    out = add_health_labels(add_train_rul(raw))
    out['RUL_uncapped'] = raw.groupby('unit').cycle.transform('max') - raw.cycle
    return out
