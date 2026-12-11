# Aircraft engine prognostics

## Problem & Motivation

Turbofan sensor readings reflect operating conditions as well as degradation.
This project estimates remaining useful life (RUL) with causal temporal features and training-fitted regime normalization.
Calibrated failure risk connects predictions to explicit missed-failure and false-alarm costs on simulated NASA C-MAPSS engines.

## Repository Layout

```text
src/        Reusable estimators, features, evaluation and uncertainty
scripts/    Benchmark, risk calibration and figure entry points
notebooks/  Three runnable studies: regimes, modelling, risk and costs
reports/    Compact result tables and six selected figures
docs/       Statistical, classical ML and probabilistic methods
tests/     Source-level tests using synthetic engines
```

`data/README.md` describes the download; raw data and new run outputs are ignored.
The methods documents retain historical comparisons and their limitations; the table below identifies the release results.

## Key Results Table

| Subset | Official RMSE, capped125 | Brier | ECE, 10 bins | Cost reduction vs age |
|---|---:|---:|---:|---:|
| FD001 | — | 0.0628 | 0.1031 | 54.5% |
| FD002 | 14.62 | — | — | — |
| FD003 | 13.74 | — | — | — |
| FD004 | 17.29 | — | — | — |

RMSE uses official test endpoints and the fixed GBR: 100 trees, learning rate .05, depth 3, seed 42; 40 training observations per engine.
FD002/FD004 use six training-fitted operating regimes before window-five temporal features.
[Official scores](reports/official_benchmark.json) also include uncapped-truth diagnostics; these are different targets.
FD001 was used in earlier model selection and is excluded from this official benchmark. Files and targets were historically inspected; no untouched-test claim is made.

FD001 risk metrics use GBC temporal features, a 30-cycle horizon, regularized sigmoid calibration on 20 separate engines, and four retrospective inspections per each of 20 audit engines.
Those audit engines were historically exposed. ECE uses ten equal-width probability bins; it is sensitive to the small sample and correlated inspections.
[Cost analysis](reports/cost_analysis.csv) retains Brier/ECE alongside costs: misses cost 5, false alarms cost 1; mean cost falls from .275 for age logistic to .125 for temporal GBC.
Each threshold was selected on calibration engines. Savings describe that simulated audit, not monetary aircraft maintenance savings.
Dashes mean no comparable retained measurement, not zero. Feature selection and preprocessing use fitting engines; inspection lifetime fractions define retrospective sampling and never enter model inputs.

## Selected Plots

![FD002 grouped feature ablations](reports/figures/ablations_FD002.png)
![FD001 30-cycle risk calibration](reports/figures/calibration_final_GBC_temporal_30.png)
![Engine-level confidence intervals](reports/figures/confidence_intervals.png)

The six retained images are archived research figures. The figure script redraws summary plots from the compact tables; it does not reconstruct discarded prediction-level diagnostics.

## Quickstart

Use Python 3.12. The requirements pin the original research environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
curl -L --fail 'https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1' -o /tmp/CMAPSSData.zip
python -m zipfile -e /tmp/CMAPSSData.zip data/raw
pytest -q
python scripts/run_benchmark.py
python scripts/run_benchmark.py --section ablations
python scripts/run_risk_calibration.py
python scripts/render_figures.py
jupyter lab notebooks/
```

The archive's twelve text files must sit directly in `data/raw/`; see [data instructions](data/README.md).
Tests need no download. New outputs go under ignored `results/`; curated `reports/` stays available for comparison.
The risk entry point refits age logistic and temporal GBC; the retained cost table additionally includes archived sensor and Bayesian logistic comparisons.
For a small grouped run: `python scripts/run_benchmark.py --section ablations --smoke --output results/smoke`.
The notebooks can run independently from the project root or `notebooks/` with the same Python environment.
