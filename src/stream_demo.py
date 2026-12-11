"""Live replay of a single engine, the real-time half of the project.

Trains the RUL regressor and the failure classifier on FD001, then feeds one
test engine back one cycle at a time as if the readings were arriving from a
sensor bus. Each tick prints the predicted remaining useful life, the PCA
health index and the current alert level.

    python src/stream_demo.py --unit 24 --delay 0.15
"""

import argparse
import time

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import informative_sensors, load_dataset
from health_index import HealthIndex

WARN_RUL = 60
CRITICAL_RUL = 30


def build_models(train, sensors):
    """Fit the two models the dashboard needs, plus the health index."""
    features = train[sensors + ["cycle"]]

    regressor = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=0, n_jobs=-1
    )
    regressor.fit(features, train["RUL"])

    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    classifier.fit(features, train["fail_soon"])

    index = HealthIndex(sensors=sensors).fit(train)
    return regressor, classifier, index


def alert_level(rul_pred, fail_prob):
    if rul_pred <= CRITICAL_RUL or fail_prob >= 0.85:
        return "CRITICAL - ground the engine"
    if rul_pred <= WARN_RUL or fail_prob >= 0.5:
        return "WARN - schedule maintenance"
    return "OK"


def replay(unit, delay, dataset):
    train, test = load_dataset(dataset)
    sensors = informative_sensors(train)
    regressor, classifier, index = build_models(train, sensors)

    engine = test[test["unit"] == unit].sort_values("cycle")
    if engine.empty:
        raise SystemExit(f"engine {unit} is not in {dataset} test set")

    print(f"streaming engine {unit} of {dataset}: {len(engine)} cycles")
    print(f"{'cycle':>6} {'RUL_pred':>9} {'health':>7} {'P(fail)':>8}  alert")

    for _, row in engine.iterrows():
        features = row[sensors + ["cycle"]].to_frame().T
        rul_pred = float(regressor.predict(features)[0])
        fail_prob = float(classifier.predict_proba(features)[0, 1])
        health = float(index.transform(features)[0])

        print(
            f"{int(row['cycle']):>6} {rul_pred:>9.1f} {health:>7.2f} "
            f"{fail_prob:>8.2f}  {alert_level(rul_pred, fail_prob)}"
        )
        time.sleep(delay)

    print(f"\ntrue RUL at last observed cycle: {engine['RUL'].iloc[-1]:.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", type=int, default=24, help="test engine id")
    parser.add_argument("--delay", type=float, default=0.15, help="seconds per cycle")
    parser.add_argument("--dataset", default="FD001")
    args = parser.parse_args()
    replay(args.unit, args.delay, args.dataset)


if __name__ == "__main__":
    main()
