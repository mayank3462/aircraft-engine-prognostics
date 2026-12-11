"""Synthetic engines keep unit tests independent of raw downloads."""
import numpy as np
import pandas as pd
import pytest
from data import COLUMNS, add_train_rul, add_health_labels


@pytest.fixture(autouse=True)
def synthetic_training_engines(monkeypatch):
    import cv_framework
    import research_data

    def training(dataset='FD001'):
        rng = np.random.default_rng(42)
        units, cycles = [], []
        for unit in range(1, 101):
            length = 160 + unit % 100
            units.extend([unit] * length)
            cycles.extend(range(1, length + 1))
        frame = pd.DataFrame({'unit': units, 'cycle': cycles})
        regime = np.arange(len(frame)) % 6
        for j in range(1, 4):
            frame[f'op{j}'] = regime * (j + 1.) + rng.normal(0, .01, len(frame))
        for j in range(1, 22):
            frame[f's{j}'] = frame.cycle * .02*j + regime*2 + rng.normal(0, .1, len(frame))
        frame = add_health_labels(add_train_rul(frame[COLUMNS]))
        frame['RUL_uncapped'] = frame.groupby('unit').cycle.transform('max') - frame.cycle
        return frame

    monkeypatch.setattr(cv_framework, 'research_train', training)
    monkeypatch.setattr(research_data, 'research_train', training)
