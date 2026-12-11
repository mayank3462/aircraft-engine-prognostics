"""Task-specific metrics and engine-level bootstrap comparison."""
import numpy as np
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    precision_recall_fscore_support, roc_auc_score, average_precision_score,
    confusion_matrix, brier_score_loss)
from data import nasa_score


def regression_metrics(y, pred):
    return dict(rmse=float(mean_squared_error(y, pred)**.5), mae=float(mean_absolute_error(y, pred)),
                r2=float(r2_score(y, pred)), nasa_score=nasa_score(y, pred))


def classification_metrics(y, pred, probabilities=None, labels=None):
    binary = probabilities is not None and np.asarray(probabilities).ndim == 1
    if binary and labels is None:
        labels = [0, 1]
    pr, re, f1, _ = precision_recall_fscore_support(y, pred, average='binary' if binary else 'macro', zero_division=0)
    result = dict(precision=float(pr), recall=float(re), f1=float(f1),
                  accuracy=float(np.mean(np.asarray(y) == pred)),
                  labels=list(labels) if labels is not None else sorted(set(y)),
                  confusion_matrix=confusion_matrix(y, pred, labels=labels).tolist())
    if binary:
        result['brier'] = float(brier_score_loss(y, probabilities))
        if len(np.unique(y)) == 2:
            result.update(roc_auc=float(roc_auc_score(y, probabilities)),
                          pr_auc_average_precision=float(average_precision_score(y, probabilities)))
        else:
            # A single-class inspection sample cannot assess positive-class
            # discrimination; do not present undefined recall/F1 as evidence.
            for name in ['precision', 'recall', 'f1']:
                result.pop(name)
    return result


def paired_rmse_bootstrap(y, baseline, candidate, seed=42, n=2000):
    """One endpoint per engine: resample engines, report candidate-minus-baseline RMSE."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, baseline, candidate))
    idx = rng.integers(0, len(y), (n, len(y)))
    diff = np.sqrt(np.mean((y[idx]-b[idx])**2, axis=1))-np.sqrt(np.mean((y[idx]-a[idx])**2, axis=1))
    return dict(delta_rmse=float(np.sqrt(np.mean((y-b)**2))-np.sqrt(np.mean((y-a)**2))),
                ci95=np.quantile(diff, [.025,.975]).tolist(), bootstrap_replicates=n)
