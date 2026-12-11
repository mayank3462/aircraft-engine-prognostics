"""Plot benchmark, ablation and cost summaries without prediction dumps."""
from pathlib import Path
import argparse
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/cmapss-matplotlib')
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'reports')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/figures')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    benchmark = pd.read_json(args.input / 'official_benchmark.json')
    benchmark = benchmark[benchmark.target == 'clipped125']
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(benchmark.dataset, benchmark.rmse)
    ax.set(xlabel='Official test subset', ylabel='RMSE (capped at 125 cycles)')
    fig.tight_layout(); fig.savefig(args.output / 'benchmark.png', dpi=160); plt.close(fig)
    ablations = pd.read_csv(args.input / 'ablation_summary.csv')
    for dataset, rows in ablations.groupby('dataset'):
        rows = rows.sort_values('mean_rmse')
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.barh(rows.features, rows.mean_rmse, xerr=rows.fold_sd)
        ax.set(xlabel='Mean grouped CV RMSE (error bars: fold SD)', title=dataset)
        fig.tight_layout(); fig.savefig(args.output / f'ablations_{dataset}.png', dpi=160); plt.close(fig)
    costs = pd.read_csv(args.input / 'cost_analysis.csv')
    costs = costs[(costs.horizon == 30) & (costs.miss_cost == 5)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(costs.model, costs.audit_cost)
    ax.set(ylabel='Mean audit cost (miss=5, false alarm=1)', title='FD001, 30-cycle horizon')
    fig.tight_layout(); fig.savefig(args.output / 'cost_comparison.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
