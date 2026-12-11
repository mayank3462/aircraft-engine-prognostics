"""Loading and feature preparation for the NASA C-MAPSS turbofan dataset.

The raw files are whitespace-separated with no header. Each row is one
operating cycle of one engine:

    unit  cycle  op1 op2 op3  s1 ... s21

Training trajectories run all the way to failure, so the remaining useful
life (RUL) of a training row is simply the number of cycles left before the
engine's final cycle. Test trajectories stop some time before failure and the
matching RUL_FDxxx.txt file gives the RUL at that final observed cycle.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + OP_COLS + SENSOR_COLS

# Sensors that never move in FD001/FD003. Kept as a documented default so the
# notebook can show the variance check that justifies dropping them.
CONSTANT_SENSORS = ["s1", "s5", "s10", "s16", "s18", "s19"]

# Above this many cycles the degradation signal is flat, so the usual
# convention is to treat RUL as saturated. Without the cap the regression
# targets are dominated by healthy engines that carry no information.
RUL_CAP = 125


def load_split(dataset="FD001", split="train", data_dir=DATA_DIR):
    """Read one raw C-MAPSS file into a DataFrame with named columns."""
    path = Path(data_dir) / f"{split}_{dataset}.txt"
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df


def load_rul(dataset="FD001", data_dir=DATA_DIR):
    """Read the true RUL of each test engine at its last observed cycle."""
    path = Path(data_dir) / f"RUL_{dataset}.txt"
    rul = pd.read_csv(path, sep=r"\s+", header=None, names=["rul_at_end"])
    rul.insert(0, "unit", np.arange(1, len(rul) + 1))
    return rul


def add_train_rul(df, cap=RUL_CAP):
    """Add a piecewise-linear RUL column to a training set."""
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["RUL"] = (last_cycle - df["cycle"]).clip(upper=cap)
    return df


def add_test_rul(df, rul, cap=RUL_CAP):
    """Add the RUL column to a test set using the ground-truth end values."""
    if (rul["unit"].duplicated().any() or (rul["rul_at_end"] < 0).any()
            or not np.isfinite(rul["rul_at_end"].to_numpy(dtype=float)).all()):
        raise ValueError("RUL table needs unique unit IDs and nonnegative RUL")
    df = df.copy()
    # Map by unit instead of merging: preserve arbitrary row indices and order.
    end_rul = df["unit"].map(rul.set_index("unit")["rul_at_end"])
    if end_rul.isna().any():
        raise ValueError("Missing endpoint RUL for a test engine")
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = (end_rul + last_cycle - df["cycle"]).clip(upper=cap)
    return df


def add_health_labels(df, warn=60, critical=30):
    """Derive the classification targets used by programs 4, 8 and 9.

    ``fail_soon`` is the binary target (will the engine fail within
    ``warn`` cycles) and ``health_band`` is the three-class version.
    """
    df = df.copy()
    df["fail_soon"] = (df["RUL"] <= warn).astype(int)
    df["health_band"] = pd.cut(
        df["RUL"],
        bins=[-1, critical, warn, np.inf],
        labels=["critical", "warn", "healthy"],
    )
    return df


def informative_sensors(df, threshold=1e-6):
    """Return the sensor columns whose variance clears ``threshold``."""
    variances = df[SENSOR_COLS].var()
    return list(variances[variances > threshold].index)


def load_dataset(dataset="FD001", data_dir=DATA_DIR, cap=RUL_CAP):
    """Load a train/test pair with RUL and classification targets attached."""
    train = add_train_rul(load_split(dataset, "train", data_dir), cap=cap)
    test = add_test_rul(
        load_split(dataset, "test", data_dir), load_rul(dataset, data_dir), cap=cap
    )
    return add_health_labels(train), add_health_labels(test)


def last_cycle_rows(df):
    """Keep only the final observed cycle of each engine.

    This is the row a maintenance system actually scores in production, and
    it is the row the NASA benchmark evaluates.
    """
    idx = df.groupby("unit")["cycle"].idxmax()
    return df.loc[idx].reset_index(drop=True)


def nasa_score(y_true, y_pred):
    """The asymmetric C-MAPSS scoring function.

    Late predictions (predicting more life than the engine has) are punished
    harder than early ones, because a missed failure costs more than an
    unnecessary inspection. Lower is better.
    """
    true, pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if true.shape != pred.shape or not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("NASA score requires matched finite targets and predictions")
    d = pred - true
    return float(np.sum(np.expm1(np.where(d < 0, -d / 13, d / 10))))
