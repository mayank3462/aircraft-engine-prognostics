"""Compact causal temporal features; no global fitting or target access."""
import numpy as np
import pandas as pd


def temporal_features(frame, sensors, window=10, extended=False):
    if window < 2:
        raise ValueError('window must be >= 2')
    if frame.duplicated(['unit', 'cycle']).any():
        raise ValueError('Duplicate engine/cycle')
    f = frame.sort_values(['unit', 'cycle']).copy()
    if not f.index.is_unique:
        raise ValueError('Feature input must have unique row indices')
    parts = {'cycle': f.cycle}
    for sensor in sensors:
        s = pd.to_numeric(f[sensor], errors='coerce')
        g = s.groupby(f.unit, sort=False)
        roll = g.rolling(window, min_periods=1)
        def align(value):
            return value.reset_index(level=0, drop=True).reindex(f.index)
        parts[sensor] = s
        parts[f'{sensor}_mean{window}'] = align(roll.mean())
        parts[f'{sensor}_std{window}'] = align(roll.std(ddof=0))
        delta = g.diff()
        # A first-cycle change is defined as zero; an unknown change adjacent
        # to missing measurements remains missing for training-only imputation.
        delta.loc[f.groupby('unit').cumcount() == 0] = 0.
        parts[f'{sensor}_delta'] = delta
        parts[f'{sensor}_ewm{window}'] = g.transform(lambda x: x.ewm(span=window, adjust=False).mean())
        # Difference per elapsed cycle over the available historical window.
        lag = g.shift(window-1)
        old_cycle = f.cycle.groupby(f.unit).shift(window-1)
        parts[f'{sensor}_slope{window}'] = (s-lag)/(f.cycle-old_cycle)
        # First observation is available at every prediction, unlike a future initial-window mean.
        parts[f'{sensor}_from_first'] = s - g.transform(lambda x: x.iloc[0])
        if extended:
            parts[f'{sensor}_var{window}'] = align(roll.var(ddof=0))
            parts[f'{sensor}_min{window}'] = align(roll.min())
            parts[f'{sensor}_max{window}'] = align(roll.max())
            parts[f'{sensor}_lag1'] = g.shift(1)
            parts[f'{sensor}_skew{window}'] = align(roll.skew())
            parts[f'{sensor}_kurt{window}'] = align(roll.kurt())
    return pd.DataFrame(parts, index=f.index).replace([np.inf, -np.inf], np.nan).reindex(frame.index)
