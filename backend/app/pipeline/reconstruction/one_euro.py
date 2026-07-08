"""1-Euro filter for temporal smoothing of joint positions (PRD §5.4).

Reference: Casiez, Roussel, Vogel (CHI 2012). A simple, low-latency filter
that trades jitter for lag adaptively based on signal speed.
"""
from __future__ import annotations

import math

import numpy as np


def _smoothing_factor(t_e: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * t_e
    return r / (r + 1.0)


class OneEuroFilter1D:
    def __init__(self, t0: float, x0: float, min_cutoff: float = 1.0, beta: float = 0.0,
                 d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = x0
        self.dx_prev = 0.0
        self.t_prev = t0

    def __call__(self, t: float, x: float) -> float:
        if self.t_prev is None:
            self.t_prev = t
            self.x_prev = x
            return x
        t_e = max(1e-6, t - self.t_prev)

        a_d = _smoothing_factor(t_e, self.d_cutoff)
        dx = (x - self.x_prev) / t_e
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(t_e, cutoff)
        x_hat = a * x + (1 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


class OneEuroFilterArray:
    """Apply an independent 1-Euro filter per element of a 1D array over time."""

    def __init__(self, shape: tuple[int, ...], t0: float, x0: np.ndarray, **kw) -> None:
        x0 = np.asarray(x0, dtype=np.float64).ravel()
        self._shape = shape
        self._filters = [OneEuroFilter1D(t0, v, **kw) for v in x0]

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).ravel()
        out = np.array([f(t, v) for f, v in zip(self._filters, x, strict=False)])
        return out.reshape(self._shape)
