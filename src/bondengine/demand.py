"""Price elasticity of demand estimation via log-log OLS regression.

Fits the constant-elasticity demand curve:
    Q = A * P^e   <=>   ln(Q) = ln(A) + e * ln(P)

Note on financial distinction:
    Price elasticity of demand (e = d ln Q / d ln P) measures how investor
    quantity demanded responds to changes in bond price P. This is distinct from
    modified duration (-1/P * dP/dy), which measures how a bond's price P responds
    to changes in yield y.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from bondengine.rounding import round_price, round_rate


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_ppf(p: float, df: int) -> float:
    """Two-sided inverse CDF (critical value) of Student's t for quantile p in (0.5, 1)."""
    if not (0.5 < p < 1.0):
        raise ValueError(f"p must be in (0.5, 1), got {p}")
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df}")

    target_ix = 2.0 * (1.0 - p)  # I_x(df/2, 0.5) where x = df / (df + t^2)
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = _betainc(0.5 * df, 0.5, mid)
        if val < target_ix:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    x = 0.5 * (lo + hi)
    return math.sqrt(df * (1.0 - x) / x)


@dataclass(frozen=True)
class DemandModel:
    """Fitted log-log price elasticity of demand model Q = A * P^e."""

    scale_a: float
    elasticity: float
    std_error: float
    ci_low: float
    ci_high: float
    confidence_level: float
    r_squared: float
    n_obs: int

    def estimate_demand(self, price: float) -> float:
        """Estimate quantity demanded Q at a given positive bond price P."""
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            raise ValueError(f"price must be a finite positive number, got {type(price).__name__}")
        p = float(price)
        if not math.isfinite(p) or p <= 0.0:
            raise ValueError(f"price must be strictly positive and finite, got {price!r}")
        return self.scale_a * (p ** self.elasticity)

    def to_dict(self, *, rounded: bool = True) -> dict[str, Any]:
        p_fmt = round_price if rounded else float
        r_fmt = round_rate if rounded else float
        return {
            "model": "Q = A * P^e",
            "scale_a": p_fmt(self.scale_a),
            "elasticity": r_fmt(self.elasticity),
            "std_error": r_fmt(self.std_error),
            "confidence_level": self.confidence_level,
            "ci_low": r_fmt(self.ci_low),
            "ci_high": r_fmt(self.ci_high),
            "r_squared": r_fmt(self.r_squared),
            "n_obs": self.n_obs,
            "note": (
                "Price elasticity of demand measures quantity sensitivity to price "
                "(d ln Q / d ln P) and differs from modified duration (-1/P * dP/dy), "
                "which measures price sensitivity to yield."
            ),
        }


def fit_demand_model(
    prices: Sequence[float] | np.ndarray,
    quantities: Sequence[float] | np.ndarray,
    *,
    confidence_level: float = 0.95,
) -> DemandModel:
    """Fit log-log OLS demand model ln(Q) = ln(A) + e * ln(P) with Student-t CI."""
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")

    p_arr = np.asarray(prices, dtype=np.float64)
    q_arr = np.asarray(quantities, dtype=np.float64)
    if p_arr.ndim != 1 or q_arr.ndim != 1 or len(p_arr) != len(q_arr):
        raise ValueError("prices and quantities must be 1D sequences of equal length")
    n = len(p_arr)
    if n < 3:
        raise ValueError(
            f"At least 3 (price, quantity) observations are required for confidence interval, got {n}"
        )
    if not np.all(np.isfinite(p_arr)) or not np.all(np.isfinite(q_arr)):
        raise ValueError("prices and quantities must all be finite")
    if np.any(p_arr <= 0.0) or np.any(q_arr <= 0.0):
        raise ValueError("prices and quantities must be strictly positive for log-log fit")

    x = np.log(p_arr)
    y = np.log(q_arr)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-18:
        raise ValueError("prices must vary across observations to estimate elasticity")

    slope = float(np.dot(dx, dy) / sxx)
    intercept = y_mean - slope * x_mean
    scale_a = math.exp(intercept)

    y_hat = intercept + slope * x
    residuals = y - y_hat
    sse = float(np.dot(residuals, residuals))
    sst = float(np.dot(dy, dy))
    df = n - 2
    s2 = sse / df
    se_slope = math.sqrt(s2 / sxx)

    t_crit = _student_t_ppf(0.5 + 0.5 * confidence_level, df)
    half_width = t_crit * se_slope
    r_sq = 1.0 - (sse / sst) if sst > 1e-18 else 1.0

    return DemandModel(
        scale_a=scale_a,
        elasticity=slope,
        std_error=se_slope,
        ci_low=slope - half_width,
        ci_high=slope + half_width,
        confidence_level=confidence_level,
        r_squared=r_sq,
        n_obs=n,
    )


def load_demand_data(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load (prices, quantities) from a JSON file ({'prices': [...], 'quantities': [...]})."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "prices" not in payload or "quantities" not in payload:
        raise ValueError("Demand JSON must contain 'prices' and 'quantities' lists")
    return (
        np.asarray(payload["prices"], dtype=np.float64),
        np.asarray(payload["quantities"], dtype=np.float64),
    )


def generate_synthetic_demand_data(
    scale_a: float,
    elasticity: float,
    prices: Sequence[float] | np.ndarray,
    *,
    log_noise_std: float = 0.02,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically generate synthetic (price, quantity) pairs from Q = A * P^e."""
    p_arr = np.asarray(prices, dtype=np.float64)
    if np.any(p_arr <= 0.0) or not np.all(np.isfinite(p_arr)):
        raise ValueError("prices must be finite and strictly positive")
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=log_noise_std, size=len(p_arr)) if log_noise_std > 0 else 0.0
    quantities = scale_a * np.power(p_arr, elasticity) * np.exp(noise)
    return p_arr, quantities
