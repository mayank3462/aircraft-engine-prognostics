"""Train-only sensor selection with explicit, inspectable criteria."""
import numpy as np
from data import SENSOR_COLS, CONSTANT_SENSORS
from statistical_analysis import paired_sensor_tests


def select_sensors(train, mode):
    if mode == 'original':
        return [s for s in SENSOR_COLS if s not in CONSTANT_SENSORS]
    # Raw-unit threshold is a pragmatic near-constant filter, not scale invariant.
    keep = list(train[SENSOR_COLS].var().loc[lambda s: s > 1e-4].index)
    if mode == 'variance':
        return keep
    if mode == 'correlation':
        corr = train[keep].corr().abs()
        selected = []
        for s in keep:
            if all(corr.loc[s, other] < .95 for other in selected):
                selected.append(s)
        return selected
    if mode == 'statistical':
        tests = paired_sensor_tests(train, keep)
        tests['abs_effect'] = tests.cohen_dz.abs()
        return tests[tests.q_value < .05].sort_values('abs_effect', ascending=False).head(8).sensor.tolist()
    raise ValueError(f'Unknown selection mode {mode}')
