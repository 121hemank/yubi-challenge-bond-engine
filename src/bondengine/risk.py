"""Analytic and finite-difference bond risk measures (duration, convexity, DV01, KRD)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence

import numpy as np

from bondengine.curve import ZeroCurve
from bondengine.pricing import (
    _discount_times,
    accrued_interest,
    build_cash_flows,
    generate_bond_schedule,
    price_from_curve,
    price_from_yield,
    resolve_settlement_date,
)
from bondengine.rounding import round_price, round_rate
from bondengine.termsheet import BondTermSheet

DEFAULT_KEY_TENORS: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)


@dataclass(frozen=True)
class RiskMetrics:
    """Analytic yield-based risk metrics for a bond."""

    bond_id: str
    settlement_date: date
    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float

    def to_dict(self, *, rounded: bool = True) -> dict[str, Any]:
        p_fmt = round_price if rounded else float
        r_fmt = round_rate if rounded else float
        return {
            "bond_id": self.bond_id,
            "settlement_date": self.settlement_date.isoformat(),
            "clean_price": p_fmt(self.clean_price),
            "dirty_price": p_fmt(self.dirty_price),
            "accrued_interest": p_fmt(self.accrued_interest),
            "ytm": r_fmt(self.ytm),
            "macaulay_duration": r_fmt(self.macaulay_duration),
            "modified_duration": r_fmt(self.modified_duration),
            "convexity": r_fmt(self.convexity),
            "dv01": p_fmt(self.dv01),
        }


@dataclass(frozen=True)
class KeyRateDurationReport:
    """Curve-based effective duration, convexity, and key-rate durations."""

    bond_id: str
    settlement_date: date
    base_dirty_price: float
    effective_duration: float
    effective_convexity: float
    key_rate_durations: dict[float, float]
    key_rate_dv01s: dict[float, float]

    def to_dict(self, *, rounded: bool = True) -> dict[str, Any]:
        p_fmt = round_price if rounded else float
        r_fmt = round_rate if rounded else float
        return {
            "bond_id": self.bond_id,
            "settlement_date": self.settlement_date.isoformat(),
            "base_dirty_price": p_fmt(self.base_dirty_price),
            "effective_duration": r_fmt(self.effective_duration),
            "effective_convexity": r_fmt(self.effective_convexity),
            "key_rate_durations": {
                str(k): r_fmt(v) for k, v in self.key_rate_durations.items()
            },
            "key_rate_dv01s": {
                str(k): p_fmt(v) for k, v in self.key_rate_dv01s.items()
            },
        }


def compute_risk_metrics(
    terms: BondTermSheet,
    ytm: float,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
) -> RiskMetrics:
    """Compute analytic Macaulay duration, modified duration, convexity, and DV01."""
    comp_freq = compounding_frequency or terms.effective_compounding_frequency
    settle = resolve_settlement_date(
        terms, valuation_date=valuation_date, settlement_date=settlement_date
    )
    sched = generate_bond_schedule(terms)
    all_cfs = build_cash_flows(terms, schedule=sched)
    future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
    if not future_cfs:
        raise ValueError(f"No remaining cash flows after settlement_date {settle.isoformat()}")

    times = _discount_times(terms, future_cfs, settle, comp_freq)
    amounts = np.array([cf.total_cash_flow for cf in future_cfs], dtype=np.float64)

    base = 1.0 + ytm / comp_freq
    if base <= 0.0:
        raise ValueError(f"ytm ({ytm}) must be > -{comp_freq}")

    dfs = np.power(base, -comp_freq * times)
    pvs = amounts * dfs
    dirty = float(np.sum(pvs))
    accrued = accrued_interest(terms, settle, schedule=sched)
    clean = dirty - accrued

    mac = float(np.dot(times, pvs) / dirty)
    mod = mac / base
    conv = float(np.dot(times * (times + 1.0 / comp_freq), pvs) / (dirty * base * base))
    dv01_val = dirty * mod * 1e-4

    return RiskMetrics(
        bond_id=terms.bond_id,
        settlement_date=settle,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        ytm=float(ytm),
        macaulay_duration=mac,
        modified_duration=mod,
        convexity=conv,
        dv01=dv01_val,
    )


def macaulay_duration(
    terms: BondTermSheet,
    ytm: float,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
) -> float:
    return compute_risk_metrics(
        terms,
        ytm,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
        compounding_frequency=compounding_frequency,
    ).macaulay_duration


def modified_duration(
    terms: BondTermSheet,
    ytm: float,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
) -> float:
    return compute_risk_metrics(
        terms,
        ytm,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
        compounding_frequency=compounding_frequency,
    ).modified_duration


def convexity(
    terms: BondTermSheet,
    ytm: float,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
) -> float:
    return compute_risk_metrics(
        terms,
        ytm,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
        compounding_frequency=compounding_frequency,
    ).convexity


def dv01(
    terms: BondTermSheet,
    ytm: float,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
) -> float:
    return compute_risk_metrics(
        terms,
        ytm,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
        compounding_frequency=compounding_frequency,
    ).dv01


def finite_difference_risk(
    terms: BondTermSheet,
    ytm: float,
    *,
    bump_bp: float = 0.5,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
) -> dict[str, float]:
    """Central finite-difference modified duration, convexity, and DV01 wrt YTM."""
    if bump_bp <= 0.0:
        raise ValueError("bump_bp must be strictly positive")
    dy = bump_bp * 1e-4

    p0 = price_from_yield(
        terms,
        ytm,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
        compounding_frequency=compounding_frequency,
    ).dirty_price
    p_up = price_from_yield(
        terms,
        ytm + dy,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
        compounding_frequency=compounding_frequency,
    ).dirty_price
    p_dn = price_from_yield(
        terms,
        ytm - dy,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
        compounding_frequency=compounding_frequency,
    ).dirty_price

    mod_fd = (p_dn - p_up) / (2.0 * dy * p0)
    conv_fd = (p_dn - 2.0 * p0 + p_up) / (dy * dy * p0)
    dv01_fd = ((p_dn - p_up) / (2.0 * bump_bp))
    return {
        "modified_duration": mod_fd,
        "convexity": conv_fd,
        "dv01": dv01_fd,
    }


def key_rate_durations(
    terms: BondTermSheet,
    curve: ZeroCurve,
    *,
    key_tenors: Sequence[float] = DEFAULT_KEY_TENORS,
    bump_bp: float = 1.0,
    z_spread_value: float = 0.0,
    spread_compounding: int = 0,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
) -> KeyRateDurationReport:
    """Compute effective duration, effective convexity, and tent-shifted key rate durations."""
    if bump_bp <= 0.0:
        raise ValueError("bump_bp must be strictly positive")
    tenors = tuple(sorted(float(t) for t in key_tenors))
    if not tenors or any(t <= 0.0 for t in tenors):
        raise ValueError("key_tenors must be non-empty positive numbers")

    bump = bump_bp * 1e-4
    base_res = price_from_curve(
        terms,
        curve,
        z_spread_value=z_spread_value,
        spread_compounding=spread_compounding,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
    )
    p0 = base_res.dirty_price

    # Parallel curve shift for effective duration and effective convexity.
    p_par_up = price_from_curve(
        terms,
        curve.shift_parallel(bump, compounding=0),
        z_spread_value=z_spread_value,
        spread_compounding=spread_compounding,
        settlement_date=base_res.settlement_date,
    ).dirty_price
    p_par_dn = price_from_curve(
        terms,
        curve.shift_parallel(-bump, compounding=0),
        z_spread_value=z_spread_value,
        spread_compounding=spread_compounding,
        settlement_date=base_res.settlement_date,
    ).dirty_price

    eff_dur = (p_par_dn - p_par_up) / (2.0 * bump * p0)
    eff_conv = (p_par_dn - 2.0 * p0 + p_par_up) / (bump * bump * p0)

    krd_map: dict[float, float] = {}
    krdv01_map: dict[float, float] = {}
    for i, t in enumerate(tenors):
        prev_t = tenors[i - 1] if i > 0 else None
        next_t = tenors[i + 1] if i + 1 < len(tenors) else None

        c_up = curve.shift_key_rate(t, prev_t, next_t, bump)
        c_dn = curve.shift_key_rate(t, prev_t, next_t, -bump)

        p_up = price_from_curve(
            terms,
            c_up,
            z_spread_value=z_spread_value,
            spread_compounding=spread_compounding,
            settlement_date=base_res.settlement_date,
        ).dirty_price
        p_dn = price_from_curve(
            terms,
            c_dn,
            z_spread_value=z_spread_value,
            spread_compounding=spread_compounding,
            settlement_date=base_res.settlement_date,
        ).dirty_price

        krd_map[t] = (p_dn - p_up) / (2.0 * bump * p0)
        krdv01_map[t] = (p_dn - p_up) / (2.0 * bump_bp)

    return KeyRateDurationReport(
        bond_id=terms.bond_id,
        settlement_date=base_res.settlement_date,
        base_dirty_price=p0,
        effective_duration=eff_dur,
        effective_convexity=eff_conv,
        key_rate_durations=krd_map,
        key_rate_dv01s=krdv01_map,
    )
