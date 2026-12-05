"""Yield curve construction, par/zero bootstrapping, and log-linear DF interpolation.

Interpolation and extrapolation rules:
- Interior (t_1 <= t <= t_n): log-linear interpolation on discount factors,
  i.e., linear interpolation on ln(DF(t)).
- Short end (0 <= t < t_1): log-linear interpolation between (0, 1.0) and
  (t_1, DF_1), equivalent to a flat continuous zero rate r(t) = r_1.
- Long end (t > t_n): flat instantaneous forward rate extrapolation using the
  terminal segment's forward rate f_last = -(ln(DF_n) - ln(DF_{n-1})) / (t_n - t_{n-1})
  (or -ln(DF_1) / t_1 when n == 1).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCount, parse_day_count, year_fraction
from bondengine.schedule import generate_schedule

_TENOR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([MYWDmywd])\s*$")


def _require_date(value: object, name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{name} must be a datetime.date, got {type(value).__name__}")
    return value


def parse_tenor_years(tenor: float | int | str) -> float:
    """Convert a numeric year fraction or tenor string ('6M', '2Y') into years."""
    if isinstance(tenor, (int, float)) and not isinstance(tenor, bool):
        val = float(tenor)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Tenor in years must be finite and > 0, got {tenor!r}")
        return val
    if isinstance(tenor, str):
        m = _TENOR_RE.match(tenor)
        if not m:
            raise ValueError(f"Invalid tenor string '{tenor}' (expected e.g. '6M', '2Y')")
        qty = float(m.group(1))
        unit = m.group(2).upper()
        if qty <= 0.0:
            raise ValueError(f"Tenor must be > 0, got '{tenor}'")
        if unit == "Y":
            return qty
        if unit == "M":
            return qty / 12.0
        if unit == "W":
            return qty / 52.0
        return qty / 365.0
    raise ValueError(f"Tenor must be a number or string, got {type(tenor).__name__}")


def _validate_curve_day_count(dc: DayCount | str) -> DayCount:
    parsed = parse_day_count(dc)
    if parsed == DayCount.ACT_ACT_ICMA:
        raise ValueError(
            "ZeroCurve day_count cannot be Actual/Actual ICMA without coupon periods; "
            "use Actual/365 Fixed, Actual/360, 30/360 Bond Basis, or 30E/360"
        )
    return parsed


def _df_from_zero(rate: float, t: float, compounding: int) -> float:
    if compounding == 0:
        return math.exp(-rate * t)
    if compounding in (1, 2, 4, 12):
        base = 1.0 + rate / compounding
        if base <= 0.0:
            raise ValueError(f"Periodic zero rate {rate} must be > -{compounding}")
        return base ** (-compounding * t)
    raise ValueError(f"compounding must be 0 (continuous) or in (1, 2, 4, 12), got {compounding}")


def _zero_from_df(df: float, t: float, compounding: int) -> float:
    if t <= 0.0:
        raise ValueError(f"t must be strictly positive to convert DF to zero rate, got {t}")
    if compounding == 0:
        return -math.log(df) / t
    if compounding in (1, 2, 4, 12):
        return compounding * (df ** (-1.0 / (compounding * t)) - 1.0)
    raise ValueError(f"compounding must be 0 (continuous) or in (1, 2, 4, 12), got {compounding}")


@dataclass(frozen=True)
class ZeroCurve:
    """Deterministic discount-factor curve with log-linear interpolation."""

    valuation_date: date
    times: np.ndarray
    discount_factors: np.ndarray
    day_count: DayCount = DayCount.ACT_365_FIXED

    def __post_init__(self) -> None:
        val_date = _require_date(self.valuation_date, "valuation_date")
        dc = _validate_curve_day_count(self.day_count)

        t_arr = np.asarray(self.times, dtype=np.float64)
        df_arr = np.asarray(self.discount_factors, dtype=np.float64)
        if t_arr.ndim != 1 or df_arr.ndim != 1 or len(t_arr) != len(df_arr):
            raise ValueError("times and discount_factors must be 1D arrays of equal length")
        if len(t_arr) == 0:
            raise ValueError("Curve must have at least one pillar")
        if not np.all(np.isfinite(t_arr)) or not np.all(np.isfinite(df_arr)):
            raise ValueError("Curve times and discount factors must be finite")
        if np.any(t_arr <= 0.0):
            raise ValueError("Curve pillar times must be strictly positive (> 0)")
        if np.any(np.diff(t_arr) <= 0.0):
            raise ValueError("Curve pillar times must be strictly increasing")
        if np.any(df_arr <= 0.0):
            raise ValueError("Discount factors must be strictly positive")

        t_arr = t_arr.copy()
        df_arr = df_arr.copy()
        t_arr.setflags(write=False)
        df_arr.setflags(write=False)
        log_dfs = np.log(df_arr)
        log_dfs.setflags(write=False)

        object.__setattr__(self, "valuation_date", val_date)
        object.__setattr__(self, "day_count", dc)
        object.__setattr__(self, "times", t_arr)
        object.__setattr__(self, "discount_factors", df_arr)
        object.__setattr__(self, "_log_dfs", log_dfs)

    def time_from_date(self, target_date: date) -> float:
        """Compute curve year fraction from valuation_date to target_date."""
        d = _require_date(target_date, "target_date")
        if d < self.valuation_date:
            raise ValueError(
                f"target_date ({d.isoformat()}) cannot be before valuation_date ({self.valuation_date.isoformat()})"
            )
        if d == self.valuation_date:
            return 0.0
        return year_fraction(self.valuation_date, d, self.day_count)

    def _resolve_times(self, pillars: Sequence[float | int | date | str]) -> np.ndarray:
        out = np.empty(len(pillars), dtype=np.float64)
        for i, p in enumerate(pillars):
            if isinstance(p, date) and not isinstance(p, datetime):
                out[i] = self.time_from_date(p)
            elif isinstance(p, str):
                # Support ISO date strings or tenor strings like '2Y'
                try:
                    d = date.fromisoformat(p.strip())
                except ValueError:
                    out[i] = parse_tenor_years(p)
                else:
                    out[i] = year_fraction(self.valuation_date, d, self.day_count)
            else:
                out[i] = parse_tenor_years(p)
        return out

    def discount_factors_at(self, times: np.ndarray | Sequence[float]) -> np.ndarray:
        """Vectorized log-linear DF interpolation with flat-zero short & flat-forward long extrapolation."""
        q = np.asarray(times, dtype=np.float64)
        if np.any(q < 0.0) or not np.all(np.isfinite(q)):
            raise ValueError("Query times must be finite and non-negative")

        t_knots = self.times
        log_knots = self._log_dfs  # type: ignore[attr-defined]

        # Prepend (0.0, 0.0) so [0, t_1] interpolates flat zero rate r_1.
        ext_t = np.concatenate(([0.0], t_knots))
        ext_log = np.concatenate(([0.0], log_knots))

        log_res = np.interp(q, ext_t, ext_log)

        # Long-end extrapolation: flat instantaneous forward rate from last segment (or t_1 if len==1).
        mask_long = q > t_knots[-1]
        if np.any(mask_long):
            if len(t_knots) >= 2:
                f_last = -(log_knots[-1] - log_knots[-2]) / (t_knots[-1] - t_knots[-2])
            else:
                f_last = -log_knots[0] / t_knots[0]
            log_res[mask_long] = log_knots[-1] - f_last * (q[mask_long] - t_knots[-1])

        return np.exp(log_res)

    def discount_factor(self, t_or_date: float | date) -> float:
        """Return interpolated/extrapolated discount factor at a year fraction or date."""
        if isinstance(t_or_date, date):
            t = self.time_from_date(t_or_date)
        else:
            if isinstance(t_or_date, bool) or not isinstance(t_or_date, (int, float)):
                raise ValueError(f"Expected float or date, got {type(t_or_date).__name__}")
            t = float(t_or_date)
        if t == 0.0:
            return 1.0
        return float(self.discount_factors_at(np.array([t], dtype=np.float64))[0])

    def zero_rate(self, t_or_date: float | date, compounding: int = 0) -> float:
        """Implied zero rate at `t_or_date` under continuous (0) or periodic compounding."""
        t = self.time_from_date(t_or_date) if isinstance(t_or_date, date) else float(t_or_date)
        if t <= 0.0:
            raise ValueError("t must be strictly positive for zero_rate")
        df = self.discount_factor(t)
        return _zero_from_df(df, t, compounding)

    def forward_rate(
        self, t1: float | date, t2: float | date, compounding: int = 0
    ) -> float:
        """Implied forward rate between t1 < t2."""
        s1 = self.time_from_date(t1) if isinstance(t1, date) else float(t1)
        s2 = self.time_from_date(t2) if isinstance(t2, date) else float(t2)
        if s2 <= s1 or s1 < 0.0:
            raise ValueError(f"Require 0 <= t1 < t2, got t1={s1}, t2={s2}")
        df1 = self.discount_factor(s1)
        df2 = self.discount_factor(s2)
        dt = s2 - s1
        ratio = df1 / df2
        if compounding == 0:
            return math.log(ratio) / dt
        if compounding in (1, 2, 4, 12):
            return compounding * (ratio ** (1.0 / (compounding * dt)) - 1.0)
        raise ValueError(f"compounding must be 0 or in (1, 2, 4, 12), got {compounding}")

    def shift_parallel(self, shift: float, compounding: int = 0) -> ZeroCurve:
        """Return a new curve shifted by a constant parallel spread on zero rates."""
        if not math.isfinite(shift):
            raise ValueError(f"shift must be finite, got {shift}")
        if compounding == 0:
            new_dfs = self.discount_factors * np.exp(-shift * self.times)
        elif compounding in (1, 2, 4, 12):
            zeros = np.array(
                [_zero_from_df(float(df), float(t), compounding) for df, t in zip(self.discount_factors, self.times)],
                dtype=np.float64,
            )
            new_dfs = np.array(
                [_df_from_zero(float(z + shift), float(t), compounding) for z, t in zip(zeros, self.times)],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"compounding must be 0 or in (1, 2, 4, 12), got {compounding}")
        return ZeroCurve(
            valuation_date=self.valuation_date,
            times=self.times,
            discount_factors=new_dfs,
            day_count=self.day_count,
        )

    def shift_key_rate(
        self,
        tenor: float,
        prev_tenor: float | None,
        next_tenor: float | None,
        bump: float,
    ) -> ZeroCurve:
        """Return a curve shifted by a triangular (tent) key-rate bump on continuous zero rates.

        Key-rate tent vertices (prev_tenor, tenor, next_tenor) are merged into the
        curve's pillar grid so the sum of tent shifts across a key-rate ladder equals
        an exact parallel shift at every maturity.
        """
        extra = [tenor]
        if prev_tenor is not None and prev_tenor > 0.0:
            extra.append(prev_tenor)
        if next_tenor is not None and next_tenor > 0.0:
            extra.append(next_tenor)

        grid_t = np.unique(np.concatenate((self.times, np.asarray(extra, dtype=np.float64))))
        base_dfs = self.discount_factors_at(grid_t)

        weights = np.zeros_like(grid_t)
        for i, t in enumerate(grid_t):
            if t <= tenor:
                if prev_tenor is None:
                    weights[i] = 1.0
                elif t > prev_tenor:
                    weights[i] = (t - prev_tenor) / (tenor - prev_tenor)
            else:
                if next_tenor is None:
                    weights[i] = 1.0
                elif t < next_tenor:
                    weights[i] = (next_tenor - t) / (next_tenor - tenor)

        new_dfs = base_dfs * np.exp(-(bump * weights) * grid_t)
        return ZeroCurve(
            valuation_date=self.valuation_date,
            times=grid_t,
            discount_factors=new_dfs,
            day_count=self.day_count,
        )

    @classmethod
    def from_discount_factors(
        cls,
        valuation_date: date,
        pillars: Sequence[float | int | date | str],
        discount_factors: Sequence[float],
        *,
        day_count: DayCount | str = DayCount.ACT_365_FIXED,
    ) -> ZeroCurve:
        val_date = _require_date(valuation_date, "valuation_date")
        dc = _validate_curve_day_count(day_count)
        if len(pillars) != len(discount_factors) or len(pillars) == 0:
            raise ValueError("pillars and discount_factors must be non-empty and equal length")

        # Temporary instance helper for pillar resolution.
        times = np.empty(len(pillars), dtype=np.float64)
        for i, p in enumerate(pillars):
            if isinstance(p, date) and not isinstance(p, datetime):
                times[i] = year_fraction(val_date, p, dc)
            elif isinstance(p, str):
                try:
                    d = date.fromisoformat(p.strip())
                except ValueError:
                    times[i] = parse_tenor_years(p)
                else:
                    times[i] = year_fraction(val_date, d, dc)
            else:
                times[i] = parse_tenor_years(p)

        order = np.argsort(times)
        sorted_t = times[order]
        sorted_df = np.asarray(discount_factors, dtype=np.float64)[order]
        return cls(
            valuation_date=val_date,
            times=sorted_t,
            discount_factors=sorted_df,
            day_count=dc,
        )

    @classmethod
    def from_zero_rates(
        cls,
        valuation_date: date,
        pillars: Sequence[float | int | date | str],
        zero_rates: Sequence[float],
        *,
        day_count: DayCount | str = DayCount.ACT_365_FIXED,
        compounding: int = 0,
    ) -> ZeroCurve:
        if len(pillars) != len(zero_rates) or len(pillars) == 0:
            raise ValueError("pillars and zero_rates must be non-empty and equal length")

        val_date = _require_date(valuation_date, "valuation_date")
        dc = _validate_curve_day_count(day_count)

        times: list[float] = []
        for p in pillars:
            if isinstance(p, date) and not isinstance(p, datetime):
                times.append(year_fraction(val_date, p, dc))
            elif isinstance(p, str):
                try:
                    d = date.fromisoformat(p.strip())
                except ValueError:
                    times.append(parse_tenor_years(p))
                else:
                    times.append(year_fraction(val_date, d, dc))
            else:
                times.append(parse_tenor_years(p))

        pairs = sorted(zip(times, zero_rates), key=lambda x: x[0])
        sorted_t = np.array([t for t, _ in pairs], dtype=np.float64)
        sorted_dfs = np.array(
            [_df_from_zero(float(r), float(t), compounding) for t, r in pairs],
            dtype=np.float64,
        )
        return cls(
            valuation_date=val_date,
            times=sorted_t,
            discount_factors=sorted_dfs,
            day_count=dc,
        )

    @classmethod
    def bootstrap_par_curve(
        cls,
        valuation_date: date,
        pillars: Sequence[float | int | date | str],
        par_rates: Sequence[float],
        *,
        frequency: int = 2,
        day_count: DayCount | str = DayCount.ACT_365_FIXED,
        calendar: str = "WEEKENDS",
        business_day_rule: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    ) -> ZeroCurve:
        """Bootstrap discount factors from par yields (or short-end money-market rates).

        When two par pillars span multiple coupon periods (e.g., 2Y -> 5Y), the
        unknown terminal DF(T_i) is solved consistently with log-linear interpolation
        across intermediate coupon dates so every input par bond reprices to exact par.
        """
        if len(pillars) != len(par_rates) or len(pillars) == 0:
            raise ValueError("pillars and par_rates must be non-empty and equal length")
        if frequency not in (1, 2, 4, 12):
            raise ValueError(f"frequency must be in (1, 2, 4, 12), got {frequency}")

        val_date = _require_date(valuation_date, "valuation_date")
        dc = _validate_curve_day_count(day_count)

        # Build each par instrument's cash-flow (times, amounts) sorted by maturity.
        instruments: list[tuple[float, np.ndarray, np.ndarray]] = []
        dt_coupon = 1.0 / frequency
        for p, rate_raw in zip(pillars, par_rates):
            rate = float(rate_raw)
            if not math.isfinite(rate):
                raise ValueError(f"par_rate must be finite, got {rate_raw!r}")

            if isinstance(p, date) and not isinstance(p, datetime):
                mat_date = p
                is_date = True
            elif isinstance(p, str):
                try:
                    mat_date = date.fromisoformat(p.strip())
                    is_date = True
                except ValueError:
                    is_date = False
                    mat_t = parse_tenor_years(p)
            else:
                is_date = False
                mat_t = parse_tenor_years(p)

            if is_date:
                if mat_date <= val_date:
                    raise ValueError(f"Par pillar date {mat_date.isoformat()} must be > valuation_date")
                mat_t = year_fraction(val_date, mat_date, dc)
                if mat_t <= dt_coupon + 1e-6:
                    cf_times = np.array([mat_t], dtype=np.float64)
                    cf_amts = np.array([1.0 + rate * mat_t], dtype=np.float64)
                else:
                    sched = generate_schedule(
                        issue_date=val_date,
                        maturity_date=mat_date,
                        frequency=frequency,
                        calendar=calendar,
                        business_day_rule=business_day_rule,
                    )
                    cf_times = np.array(
                        [year_fraction(val_date, cp.payment_date, dc) for cp in sched.periods],
                        dtype=np.float64,
                    )
                    alphas = np.array(
                        [year_fraction(cp.accrual_start, cp.accrual_end, dc) for cp in sched.periods],
                        dtype=np.float64,
                    )
                    cf_amts = rate * alphas
                    cf_amts[-1] += 1.0
                    mat_t = float(cf_times[-1])
            else:
                if mat_t <= dt_coupon + 1e-9:
                    cf_times = np.array([mat_t], dtype=np.float64)
                    cf_amts = np.array([1.0 + rate * mat_t], dtype=np.float64)
                else:
                    # Generate regular backward steps in years down to > 0.
                    steps: list[float] = []
                    cur = mat_t
                    while cur > 1e-9:
                        steps.append(cur)
                        cur -= dt_coupon
                    cf_times = np.array(sorted(steps), dtype=np.float64)
                    alphas = np.empty_like(cf_times)
                    alphas[0] = cf_times[0]
                    alphas[1:] = np.diff(cf_times)
                    cf_amts = rate * alphas
                    cf_amts[-1] += 1.0

            instruments.append((mat_t, cf_times, cf_amts))

        instruments.sort(key=lambda item: item[0])

        known_t: list[float] = []
        known_df: list[float] = []

        for mat_t, cf_times, cf_amts in instruments:
            if known_t and mat_t <= known_t[-1] + 1e-12:
                raise ValueError("Duplicate or overlapping par curve pillar maturities")

            if len(cf_times) == 1:
                # Single-period money market / zero instrument
                df_mat = 1.0 / float(cf_amts[0])
                if df_mat <= 0.0:
                    raise ValueError(f"Bootstrapped DF <= 0 at t={mat_t}")
                known_t.append(mat_t)
                known_df.append(df_mat)
                continue

            # Partition cash flows into strictly known (<= last_t) and unknown (> last_t).
            last_t = known_t[-1] if known_t else 0.0
            last_df = known_df[-1] if known_df else 1.0

            pv_known = 0.0
            if known_t:
                base_curve = cls(
                    valuation_date=val_date,
                    times=np.array(known_t, dtype=np.float64),
                    discount_factors=np.array(known_df, dtype=np.float64),
                    day_count=dc,
                )
                mask_known = cf_times <= last_t + 1e-12
                if np.any(mask_known):
                    dfs_k = base_curve.discount_factors_at(cf_times[mask_known])
                    pv_known = float(np.dot(cf_amts[mask_known], dfs_k))
                mid_mask = (~mask_known) & (cf_times < mat_t - 1e-12)
            else:
                mid_mask = cf_times < mat_t - 1e-12

            mid_times = cf_times[mid_mask]
            mid_amts = cf_amts[mid_mask]
            final_amt = float(cf_amts[-1])

            if len(mid_times) == 0:
                df_mat = (1.0 - pv_known) / final_amt
                if df_mat <= 0.0:
                    raise ValueError(f"Bootstrapped DF <= 0 at t={mat_t}")
                known_t.append(mat_t)
                known_df.append(df_mat)
            else:
                # Solve pv(df_mat) = 1.0 where DF(t_j) is log-linear between (last_t, last_df) and (mat_t, df_mat).
                weights = (mid_times - last_t) / (mat_t - last_t)

                def _err(df_x: float) -> float:
                    mid_dfs = (last_df ** (1.0 - weights)) * (df_x ** weights)
                    return pv_known + float(np.dot(mid_amts, mid_dfs)) + final_amt * df_x - 1.0

                lo, hi = 1e-9, 2.5
                f_lo, f_hi = _err(lo), _err(hi)
                if f_lo * f_hi > 0.0:
                    raise ValueError(f"Unable to bracket par bootstrap DF at t={mat_t}")
                for _ in range(80):
                    mid_df = 0.5 * (lo + hi)
                    f_mid = _err(mid_df)
                    if abs(f_mid) < 1e-13 or (hi - lo) < 1e-14:
                        df_mat = mid_df
                        break
                    if f_mid < 0.0:
                        lo = mid_df
                    else:
                        hi = mid_df
                else:
                    df_mat = 0.5 * (lo + hi)

                known_t.append(mat_t)
                known_df.append(df_mat)

        return cls(
            valuation_date=val_date,
            times=np.array(known_t, dtype=np.float64),
            discount_factors=np.array(known_df, dtype=np.float64),
            day_count=dc,
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ZeroCurve:
        """Load a ZeroCurve from a JSON-compatible dictionary."""
        if not isinstance(raw, dict):
            raise ValueError("Curve JSON must be an object")
        required = {"valuation_date", "pillars"}
        missing = sorted(required - set(raw.keys()))
        if missing:
            raise ValueError(f"Missing required curve field(s): {missing}")

        val_date = date.fromisoformat(str(raw["valuation_date"]).strip())
        dc = _validate_curve_day_count(raw.get("day_count", "Actual/365 Fixed"))
        pillars = raw["pillars"]
        mode = str(raw.get("type", "zero")).strip().lower()

        if mode == "par":
            if "par_rates" not in raw:
                raise ValueError("par curve requires 'par_rates'")
            return cls.bootstrap_par_curve(
                valuation_date=val_date,
                pillars=pillars,
                par_rates=raw["par_rates"],
                frequency=int(raw.get("frequency", 2)),
                day_count=dc,
                calendar=str(raw.get("calendar", "WEEKENDS")),
                business_day_rule=str(raw.get("business_day_rule", "Modified Following")),
            )
        if mode == "discount":
            if "discount_factors" not in raw:
                raise ValueError("discount curve requires 'discount_factors'")
            return cls.from_discount_factors(
                valuation_date=val_date,
                pillars=pillars,
                discount_factors=raw["discount_factors"],
                day_count=dc,
            )
        if mode == "zero":
            if "zero_rates" not in raw:
                raise ValueError("zero curve requires 'zero_rates'")
            return cls.from_zero_rates(
                valuation_date=val_date,
                pillars=pillars,
                zero_rates=raw["zero_rates"],
                day_count=dc,
                compounding=int(raw.get("compounding", 0)),
            )
        raise ValueError(f"Unsupported curve type '{mode}'. Expected 'par', 'zero', or 'discount'")

    @classmethod
    def from_json(cls, text: str) -> ZeroCurve:
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_file(cls, path: str | Path) -> ZeroCurve:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "valuation_date": self.valuation_date.isoformat(),
            "day_count": self.day_count.value,
            "times": [float(t) for t in self.times],
            "discount_factors": [float(df) for df in self.discount_factors],
        }
