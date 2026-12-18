"""Score the existing SPC rules on the Tennessee Eastman Process.

Limits come from fault-free training runs only. Faulty training runs are left for tuning
(step 2 of the plan); the table is computed on the testing runs, which nothing is tuned on.

A sample raises an alarm when any variable breaks any Nelson rule, scored within its own run
and in time order, so an alarm at sample t uses samples up to t only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .detectors import EWMA, PCA, Shewhart, threshold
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


def detectors(train: np.ndarray, lam: float = 0.2, explained: float = 0.9) -> dict:
    """Fit every method on fault-free training values -> {name: statistic function}."""
    pca = PCA.fit(train, explained)
    t2, spe = pca.t2(train), pca.spe(train)
    # T² and SPE as one statistic: each over its own fault-free 99th percentile, then the larger
    c_t2, c_spe = np.quantile(t2, 0.99), np.quantile(spe, 0.99)
    return {
        "Shewhart max |z|": Shewhart.fit(train),
        f"EWMA lambda={lam:g}": EWMA.fit(train, lam),
        f"PCA T² (k={pca.components})": pca.t2,
        "PCA SPE": pca.spe,
        "PCA T² or SPE": lambda v: np.maximum(pca.t2(v) / c_t2, pca.spe(v) / c_spe),
    }


def compare_arrays(train: np.ndarray, free: np.ndarray, faulty: np.ndarray, faults: list[int],
                   onset: int, false_alarm_rate: float = 0.01, lam: float = 0.2,
                   explained: float = 0.9) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Every method at the same false alarm rate, set on fault-free training runs only.

    train and free are (run, sample, variable); faulty is (fault, run, sample, variable).
    Returns (overall, detection rate per fault, median delay per fault in minutes). The false
    alarm rate measured on the fault-free testing runs shows whether the calibration holds.
    """
    overall, detection, delay = [], {}, {}
    for name, stat in detectors(train, lam, explained).items():
        train_stat = stat(train)
        limit = threshold(train_stat, false_alarm_rate)
        overall.append({"method": name, "threshold": limit,
                        "false_alarm_rate_train": float((train_stat > limit).mean()),
                        "false_alarm_rate_test": float((stat(free) > limit).mean())})
        scores = [score_fault(stat(np.asarray(faulty[i], float)) > limit, onset)
                  for i in range(len(faults))]
        detection[name] = [s["detection_rate"] for s in scores]
        delay[name] = [s["median_delay_min"] for s in scores]
    index = pd.Index(faults, name="fault")
    return (pd.DataFrame(overall), pd.DataFrame(detection, index=index).reset_index(),
            pd.DataFrame(delay, index=index).reset_index())


def compare(folder: str | Path = "data/tep", false_alarm_rate: float = 0.01,
            runs: int | None = None, lam: float = 0.2,
            explained: float = 0.9) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`compare_arrays` on the TEP files: fault-free training, fault-free and faulty testing."""
    download(folder, ("fault_free_training", "fault_free_testing", "faulty_testing"))
    train = load(folder, "fault_free_training")
    free = load(folder, "fault_free_testing")
    test = load(folder, "faulty_testing")
    return compare_arrays(
        np.asarray(train.values[train.faults.index(0), :runs], float),
        np.asarray(free.values[free.faults.index(0), :runs], float),
        test.values[:, :runs], test.faults, ONSET["testing"], false_alarm_rate, lam, explained)
