"""Refit FD001 risk baselines, calibrate on held engines and evaluate costs."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from cv_framework import partition, balanced_rows, inspection_rows, matrix_at, pipeline, risk_metrics


def expected_calibration_error(truth, probabilities):
    bins = np.minimum((probabilities * 10).astype(int), 9)
    return float(sum(np.mean(bins == b) * abs(probabilities[bins == b].mean() - truth[bins == b].mean())
                     for b in np.unique(bins)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/risk')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train, calibration, audit = partition()
    sampled = balanced_rows(train)
    cal_rows = inspection_rows(calibration, True, 44)
    audit_rows = inspection_rows(audit)
    costs, metrics = [], []
    for name, representation in [('age_logistic', 'age'), ('GBC_temporal', 'temporal')]:
        for horizon in [10, 20, 30, 60]:
            estimator = (LogisticRegression(C=1, max_iter=2000) if representation == 'age'
                         else GradientBoostingClassifier(n_estimators=60, learning_rate=.05,
                                                         max_depth=2, random_state=42))
            model = pipeline(estimator, representation).fit(
                matrix_at(train, sampled, representation), sampled.RUL_uncapped <= horizon)
            pc = model.predict_proba(matrix_at(calibration, cal_rows, representation))[:, 1]
            pa = model.predict_proba(matrix_at(audit, audit_rows, representation))[:, 1]
            yc = (cal_rows.RUL_uncapped <= horizon).to_numpy(dtype=int)
            ya = (audit_rows.RUL_uncapped <= horizon).to_numpy(dtype=int)
            calibrator = LogisticRegression(C=1, max_iter=4000).fit(
                logit(np.clip(pc, 1e-8, 1-1e-8)).reshape(-1, 1), yc)
            def calibrated(p):
                return calibrator.predict_proba(logit(np.clip(p, 1e-8, 1-1e-8)).reshape(-1, 1))[:, 1]
            cp, ap = calibrated(pc), calibrated(pa)
            metrics.append(dict(dataset='FD001', model=name, horizon=horizon,
                                method='regularized_sigmoid20', **risk_metrics(ya, ap)))
            # Thresholds use calibration labels exclusively; audit is evaluated once.
            for ratio in [1, 5, 10]:
                grid = np.linspace(.02, .98, 49)
                cc = [np.mean(((cp >= t) & (yc == 0)) + ratio*((cp < t) & (yc == 1))) for t in grid]
                threshold = float(grid[np.argmin(cc)])
                fp = (ap >= threshold) & (ya == 0)
                fn = (ap < threshold) & (ya == 1)
                costs.append(dict(model=name, horizon=horizon, miss_cost=ratio, false_alarm_cost=1,
                                  threshold=threshold, calibration_cost=float(min(cc)),
                                  audit_cost=float(np.mean(fp + ratio*fn)),
                                  false_positives=int(fp.sum()), false_negatives=int(fn.sum()),
                                  brier=metrics[-1]['brier'],
                                  ece_10_bins=expected_calibration_error(ya, ap),
                                  dataset='FD001', method='regularized_sigmoid20'))
    pd.DataFrame(costs).to_csv(args.output / 'cost_analysis.csv', index=False)
    pd.DataFrame(metrics).to_csv(args.output / 'risk_metrics.csv', index=False)
    print('Saved held-engine risk metrics and costs to', args.output)


if __name__ == '__main__':
    main()
