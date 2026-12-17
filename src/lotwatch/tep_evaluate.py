"""Score the existing SPC rules on the Tennessee Eastman Process.

Limits come from fault-free training runs only. Faulty training runs are left for tuning
(step 2 of the plan); the table is computed on the testing runs, which nothing is tuned on.

A sample raises an alarm when any variable breaks any Nelson rule, scored within its own run
and in time order, so an alarm at sample t uses samples up to t only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .spc import Limits, nelson, robust_limits
from .tep import ONSET, SAMPLE_MINUTES, TEPData, download, load

RULES = (1, 2, 5)


def fit_limits(train: TEPData) -> list[Limits | None]:
    """Median/MAD limits per variable, pooled over every fault-free training run and sample."""
    x = train.values[train.faults.index(0)]  # (run, sample, variable)
    return [robust_limits(x[:, :, j].ravel()) for j in range(x.shape[2])]


def alarms(values: np.ndarray, limits: list[Limits | None], rules=RULES) -> np.ndarray:
    """(run, sample, variable) values -> (run, sample) bool, True where any variable alarms.

    A variable without limits (constant in training) is not monitored.
    """
    out = np.zeros(values.shape[:2], bool)
    for j, lim in enumerate(limits):
        if lim is None:
            continue
        z = lim.z(values[:, :, j])
        for run in range(len(z)):
            for hit in nelson(z[run], rules).values():
                out[run] |= hit
    return out


def score_fault(alarm: np.ndarray, onset: int) -> dict:
    """Per-run alarms of one fault -> detection rate and delay.

    No false alarm rate per fault: in this dataset the samples before the onset are the same
    for every fault (they are the start of the fault-free testing runs), so it would repeat
    one number 20 times. `evaluate` reports it once, over the fault-free testing runs.
    """
    after = alarm[:, onset:]
    detected = after.any(axis=1)
    delay = after.argmax(axis=1)[detected] * SAMPLE_MINUTES
    return {
        "detection_rate": float(after.mean()),
        "runs_detected": float(detected.mean()),
        "median_delay_min": float(np.median(delay)) if len(delay) else None,
    }


def evaluate(folder: str | Path = "data/tep", runs: int | None = None,
             rules=RULES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Overall false alarm rate on fault-free testing runs, and one row per fault."""
    download(folder, ("fault_free_training", "fault_free_testing", "faulty_testing"))
    limits = fit_limits(load(folder, "fault_free_training"))
    free = load(folder, "fault_free_testing")
    free_alarm = alarms(free.values[free.faults.index(0), :runs], limits, rules)
    test = load(folder, "faulty_testing")
    rows = []
    for i, fault in enumerate(test.faults):
        alarm = alarms(test.values[i, :runs], limits, rules)
        rows.append({"fault": fault, **score_fault(alarm, ONSET["testing"])})
    overall = pd.DataFrame([{
        "rules": ",".join(map(str, rules)),
        "runs": free_alarm.shape[0],
        "monitored_variables": sum(lim is not None for lim in limits),
        "false_alarm_rate": float(free_alarm.mean()),
        "runs_with_false_alarm": float(free_alarm.any(axis=1).mean()),
    }])
    return overall, pd.DataFrame(rows)
