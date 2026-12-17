"""Textbook SPC building blocks: robust limits, Nelson rules, SYL/SBL."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Limits:
    center: float
    sigma: float

    def z(self, values) -> np.ndarray:
        return (np.asarray(values, float) - self.center) / self.sigma

    @property
    def lower(self) -> float:
        return self.center - 3 * self.sigma

    @property
    def upper(self) -> float:
        return self.center + 3 * self.sigma


def robust_limits(values) -> Limits | None:
    """Median and scaled MAD, so a few extreme lots cannot widen the limits."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None
    center = float(np.median(x))
    sigma = float(1.4826 * np.median(np.abs(x - center)))
    return Limits(center, sigma) if sigma > 0 else None


def _trailing_count(flags: np.ndarray, window: int) -> np.ndarray:
    total = np.concatenate([[0], np.cumsum(flags)])
    out = np.zeros(len(flags), int)
    if len(flags) >= window:
        out[window - 1:] = total[window:] - total[:-window]
    return out


def nelson(z, rules=(1, 2, 5)) -> dict[int, np.ndarray]:
    """Boolean mask per rule. A point is flagged when the pattern *completes* on it,
    so the result never depends on later data."""
    z = np.asarray(z, float)
    out: dict[int, np.ndarray] = {}
    for rule in rules:
        if rule == 1:    # one point beyond 3 sigma
            out[1] = np.abs(z) > 3
        elif rule == 2:  # nine in a row on one side of the centre
            out[2] = (_trailing_count(z > 0, 9) == 9) | (_trailing_count(z < 0, 9) == 9)
        elif rule == 3:  # six in a row steadily increasing or decreasing
            step = np.diff(z, prepend=np.nan)
            out[3] = (_trailing_count(step > 0, 5) == 5) | (_trailing_count(step < 0, 5) == 5)
        elif rule == 5:  # two of three beyond 2 sigma, same side
            high, low = z > 2, z < -2
            out[5] = (high & (_trailing_count(high, 3) >= 2)) | (
                low & (_trailing_count(low, 3) >= 2))
        else:
            raise ValueError(f"Nelson rule {rule} is not implemented")
    return out


def trimmed_mean_std(values) -> Limits | None:
    """Mean and standard deviation after one pass of 3-sigma outlier removal."""
    x = np.asarray(values, float)
    if len(x) < 3:
        return None
    sd = x.std(ddof=1)
    if sd > 0:
        x = x[np.abs(x - x.mean()) <= 3 * sd]
    sd = float(x.std(ddof=1))
    return Limits(float(x.mean()), sd) if sd > 0 else None
