"""Multivariate detectors for continuous processes: Shewhart, EWMA, PCA T² and SPE.

Every detector is fitted on fault-free data and turns (run, sample, variable) values into one
statistic per sample, shaped (run, sample); higher means more unusual. Each is causal: the
statistic at sample t uses samples up to t of the same run only. Alarm thresholds are set
separately (`threshold`) so that methods can be compared at the same false alarm rate.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from .spc import robust_limits


def threshold(stat: np.ndarray, false_alarm_rate: float) -> float:
    """The value exceeded by `false_alarm_rate` of fault-free samples."""
    return float(np.quantile(np.asarray(stat, float), 1 - false_alarm_rate))


@dataclass(frozen=True)
class Standardizer:
    """Per-variable median/MAD scaling, as the Nelson rules use. Constant variables drop out."""
    center: np.ndarray
    scale: np.ndarray
    keep: np.ndarray  # bool per variable

    @classmethod
    def fit(cls, train: np.ndarray) -> "Standardizer":
        limits = [robust_limits(train[..., j].ravel()) for j in range(train.shape[-1])]
        keep = np.array([lim is not None for lim in limits])
        center = np.array([lim.center if lim else 0.0 for lim in limits])
        scale = np.array([lim.sigma if lim else 1.0 for lim in limits])
        return cls(center, scale, keep)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        z = (np.asarray(values, float) - self.center) / self.scale
        return z[..., self.keep]


def ewma(z: np.ndarray, lam: float) -> np.ndarray:
    """E_t = lam * z_t + (1 - lam) * E_{t-1} along the sample axis, with E_0 = 0 (the centre).

    (run, sample, variable) in, same shape out; each run starts afresh.
    """
    if not 0 < lam <= 1:
        raise ValueError("lam must be in (0, 1]")
    return lfilter([lam], [1, lam - 1], np.asarray(z, float), axis=1)


@dataclass(frozen=True)
class Shewhart:
    """Largest |z| over the variables: Nelson rule 1 with a threshold instead of 3."""
    scaler: Standardizer

    @classmethod
    def fit(cls, train: np.ndarray) -> "Shewhart":
        return cls(Standardizer.fit(train))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return np.abs(self.scaler(values)).max(axis=-1)


@dataclass(frozen=True)
class EWMA:
    """Largest |EWMA| over the variables, each divided by its own fault-free spread.

    The spread is measured, not taken from the textbook sigma * sqrt(lam / (2 - lam)), which
    assumes independent samples: autocorrelated variables smooth far less and would dominate.
    """
    scaler: Standardizer
    lam: float
    spread: np.ndarray

    @classmethod
    def fit(cls, train: np.ndarray, lam: float = 0.2) -> "EWMA":
        scaler = Standardizer.fit(train)
        e = ewma(scaler(train), lam)
        return cls(scaler, lam, e.reshape(-1, e.shape[-1]).std(axis=0))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return np.abs(ewma(self.scaler(values), self.lam) / self.spread).max(axis=-1)


@dataclass(frozen=True)
class PCA:
    """Principal component model of fault-free data, mean-centred and scaled to unit variance.

    T² measures distance inside the model (the first k components, k chosen to explain
    `explained` of the variance); SPE measures what the model cannot reconstruct.
    """
    mean: np.ndarray
    std: np.ndarray
    loadings: np.ndarray     # (variable, k)
    eigenvalues: np.ndarray  # (k,)

    @classmethod
    def fit(cls, train: np.ndarray, explained: float = 0.9) -> "PCA":
        x = np.asarray(train, float).reshape(-1, train.shape[-1])
        mean, std = x.mean(axis=0), x.std(axis=0)
        std[std == 0] = 1.0
        eigenvalues, vectors = np.linalg.eigh(np.cov((x - mean) / std, rowvar=False))
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues, vectors = eigenvalues[order], vectors[:, order]
        k = int(np.searchsorted(np.cumsum(eigenvalues) / eigenvalues.sum(), explained) + 1)
        return cls(mean, std, vectors[:, :k], eigenvalues[:k])

    @property
    def components(self) -> int:
        return len(self.eigenvalues)

    def _scaled(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, float) - self.mean) / self.std

    def t2(self, values: np.ndarray) -> np.ndarray:
        scores = self._scaled(values) @ self.loadings
        return (scores ** 2 / self.eigenvalues).sum(axis=-1)

    def spe(self, values: np.ndarray) -> np.ndarray:
        x = self._scaled(values)
        residual = x - (x @ self.loadings) @ self.loadings.T
        return (residual ** 2).sum(axis=-1)
