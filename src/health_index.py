"""PCA-based health index (lab program 6).

The 21 sensors drift together as an engine wears out, so the first principal
component of the scaled sensor readings tracks degradation on its own. We
orient it so the index starts near 1.0 on a fresh engine and falls towards 0.0
at failure, which makes it readable as a health gauge rather than an
unsigned score.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import SENSOR_COLS, informative_sensors


class HealthIndex:
    """Fit a one-dimensional health index on healthy-vs-worn sensor data."""

    def __init__(self, sensors=None):
        self.sensors = sensors
        self.pipeline = Pipeline(
            [("scale", StandardScaler()), ("pca", PCA(n_components=1))]
        )
        self.lo = 0.0
        self.hi = 1.0
        self.sign = 1.0

    def fit(self, train):
        self.sensors = self.sensors or informative_sensors(train)
        raw = self.pipeline.fit_transform(train[self.sensors]).ravel()

        # Point the component in the direction where early cycles score high.
        early = raw[train["cycle"].to_numpy() <= 20].mean()
        late = raw[train["RUL"].to_numpy() <= 10].mean()
        self.sign = 1.0 if early > late else -1.0
        raw = raw * self.sign

        # Percentiles rather than min/max so a single outlier cycle cannot
        # squash the whole scale.
        self.lo, self.hi = np.percentile(raw, [1, 99])
        return self

    def transform(self, df):
        raw = self.pipeline.transform(df[self.sensors]).ravel() * self.sign
        return np.clip((raw - self.lo) / (self.hi - self.lo), 0.0, 1.0)

    def fit_transform(self, train):
        return self.fit(train).transform(train)

    @property
    def explained_variance(self):
        return float(self.pipeline.named_steps["pca"].explained_variance_ratio_[0])


def rolling_health(df, index, window=5):
    """Health index smoothed per engine, which is what a dashboard shows."""
    df = df.copy()
    df["health"] = index.transform(df)
    df["health_smooth"] = (
        df.groupby("unit")["health"]
        .transform(lambda s: s.rolling(window, min_periods=1).mean())
    )
    return df
