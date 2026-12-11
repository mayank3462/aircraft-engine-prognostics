"""Reproduce the fixed GBR benchmark or grouped feature ablations from raw data."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
from cv_framework import partition, inspection_rows, fold_data, save_json
from research_data import research_train
from data import load_split, load_rul, add_test_rul, last_cycle_rows
from prognostics import PrognosticRegressor
from evaluation import regression_metrics


def benchmark(output, datasets):
    records = []
    for dataset in datasets:
        train = research_train(dataset)
        model = PrognosticRegressor(regime=dataset in ['FD002', 'FD004']).fit(train, 40)
        test = add_test_rul(load_split(dataset, 'test'), load_rul(dataset), cap=None)
        rows = last_cycle_rows(test)
        prediction = model.predict(test, rows)
        for target, truth in [('clipped125', rows.RUL.clip(upper=125)),
                              ('uncapped_truth_only', rows.RUL)]:
            records.append(dict(dataset=dataset, model='fixed primary GBR',
                                features='regime_temporal' if model.regime else 'temporal',
                                target=target, n_engines=len(rows),
                                protocol='reproduction; historically inspected files',
                                **regression_metrics(truth, prediction)))
        print(dataset, records[-2]['rmse'], flush=True)
    save_json(output / 'official_benchmark.json', records)


def ablations(output, smoke=False):
    base = ['raw', 'temporal', 'only_mean', 'only_dispersion', 'only_difference',
            'only_slope', 'only_ewm', 'without_mean', 'without_dispersion',
            'without_difference', 'without_slope', 'without_ewm', 'without_anchor',
            'without_age', 'without_raw', 'plus_lag', 'plus_higher', 'variance_std']
    records = []
    for dataset in (['FD001'] if smoke else ['FD001', 'FD002']):
        fit, _, _ = partition(dataset)
        configs = ['raw', 'only_mean', 'temporal'] if smoke else base + (
            ['original', 'age_only', 'sensors_only', 'variance', 'correlation', 'statistical']
            if dataset == 'FD001' else [])
        for fold, train, valid in fold_data(fit, 2 if smoke else 3):
            rows = inspection_rows(valid)
            for features in configs:
                model = PrognosticRegressor(features=features, regime=dataset == 'FD002',
                                             trees=20 if smoke else 80).fit(train, 12 if smoke else 40)
                records.append(dict(dataset=dataset, fold=fold, features=features,
                                    n_features=len(model.columns_),
                                    **regression_metrics(rows.RUL, model.predict(valid, rows))))
    summary = pd.DataFrame(records).groupby(['dataset', 'features']).agg(
        mean_rmse=('rmse', 'mean'), fold_sd=('rmse', 'std'), n_features=('n_features', 'mean'))
    summary.to_csv(output / 'ablation_summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--section', choices=['benchmark', 'ablations'], default='benchmark')
    parser.add_argument('--datasets', nargs='+', choices=['FD002', 'FD003', 'FD004'],
                        default=['FD002', 'FD003', 'FD004'])
    parser.add_argument('--smoke', action='store_true', help='Small FD001 ablation run only')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reproduction')
    args = parser.parse_args()
    if args.smoke and args.section != 'ablations':
        parser.error('--smoke requires --section ablations')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.section == 'benchmark':
        benchmark(args.output, args.datasets)
    else:
        ablations(args.output, args.smoke)


if __name__ == '__main__':
    main()
