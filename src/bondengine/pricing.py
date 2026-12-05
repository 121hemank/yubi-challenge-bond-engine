"""Fixed and zero-coupon bond pricing, accrued interest, and YTM solver."""

from __future__ import annotations

import calendar as py_calendar
import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np

from bondengine.daycount import DayCount, year_fraction
from bondengine.rounding import round_price, round_rate
from bondengine.schedule import Schedule, generate_schedule
from bondengine.termsheet import BondTermSheet, BondType


class SolverConvergenceError(ValueError):
    """Raised when a yield or spread root-finding solver fails to converge."""


@dataclass(frozen=True)
class CashFlowRow:
    """Single contractual bond cash flow."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    year_fraction: float
    coupon_amount: float
    principal_amount: float
    total_cash_flow: float
    ref_start: date
    ref_end: date

    def to_dict(self, *, rounded: bool = True) -> dict[str, Any]:
        fmt = round_price if rounded else float
        return {
            "period_index": self.period_index,
            "accrual_start": self.accrual_start.isoformat(),
            "accrual_end": self.accrual_end.isoformat(),
            "payment_date": self.payment_date.isoformat(),
            "year_fraction": round(self.year_fraction, 8) if rounded else self.year_fraction,
            "coupon_amount": fmt(self.coupon_amount),
            "principal_amount": fmt(self.principal_amount),
            "total_cash_flow": fmt(self.total_cash_flow),
        }


@dataclass(frozen=True)
class PricingResult:
    """Deterministic valuation output for a bond."""

    bond_id: str
    settlement_date: date
    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float
    compounding_frequency: int
    cash_flows: tuple[CashFlowRow, ...]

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
            "compounding_frequency": self.compounding_frequency,
            "cash_flows": [cf.to_dict(rounded=rounded) for cf in self.cash_flows],
        }


def _require_date(value: object, name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{name} must be a datetime.date, got {type(value).__name__}")
    return value


def _step_months(anchor: date, months: int, preserve_eom: bool) -> date:
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = py_calendar.monthrange(year, month)[1]
    day = last_day if preserve_eom else min(anchor.day, last_day)
    return date(year, month, day)


def generate_bond_schedule(terms: BondTermSheet) -> Schedule:
    """Build the coupon schedule for a validated BondTermSheet."""
    return generate_schedule(
        issue_date=terms.issue_date,
        maturity_date=terms.maturity_date,
        frequency=terms.frequency,
        calendar=terms.get_calendar(),
        business_day_rule=terms.business_day_rule,
        stub_type=terms.stub_type,
        end_of_month=terms.end_of_month,
        accrual_adjusted=terms.accrual_adjusted,
        first_coupon_date=terms.first_coupon_date,
        penultimate_coupon_date=terms.penultimate_coupon_date,
    )


def resolve_settlement_date(
    terms: BondTermSheet,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
) -> date:
    """Resolve and validate settlement_date from explicit date or valuation_date + lag."""
    if (valuation_date is None) == (settlement_date is None):
        raise ValueError("Provide exactly one of valuation_date or settlement_date")

    if settlement_date is not None:
        settle = _require_date(settlement_date, "settlement_date")
    else:
        val = _require_date(valuation_date, "valuation_date")
        settle = terms.get_calendar().advance(val, terms.settlement_lag)

    if settle < terms.issue_date:
        raise ValueError(
            f"settlement_date ({settle.isoformat()}) cannot be before issue_date ({terms.issue_date.isoformat()})"
        )
    if settle >= terms.maturity_date:
        raise ValueError(
            f"settlement_date ({settle.isoformat()}) must be strictly before maturity_date ({terms.maturity_date.isoformat()})"
        )
    return settle


def build_cash_flows(
    terms: BondTermSheet,
    *,
    schedule: Schedule | None = None,
) -> tuple[CashFlowRow, ...]:
    """Build the full contractual cash-flow table for fixed or zero-coupon bonds."""
    if terms.bond_type not in (BondType.FIXED, BondType.ZERO):
        raise NotImplementedError(
            f"Bond type '{terms.bond_type.value}' pricing will be implemented in Phase 5"
        )

    sched = schedule or generate_bond_schedule(terms)
    rows: list[CashFlowRow] = []

    if terms.bond_type == BondType.ZERO:
        p = sched.periods[0]
        comp_freq = terms.effective_compounding_frequency
        if terms.day_count == DayCount.ACT_ACT_ICMA:
            ref_s = _step_months(p.accrual_end, -(12 // comp_freq), terms.end_of_month)
            yf = year_fraction(
                p.accrual_start,
                p.accrual_end,
                terms.day_count,
                ref_start=ref_s,
                ref_end=p.accrual_end,
                frequency=comp_freq,
            )
        else:
            yf = year_fraction(p.accrual_start, p.accrual_end, terms.day_count)
        rows.append(
            CashFlowRow(
                period_index=1,
                accrual_start=p.accrual_start,
                accrual_end=p.accrual_end,
                payment_date=p.payment_date,
                year_fraction=yf,
                coupon_amount=0.0,
                principal_amount=terms.face_value,
                total_cash_flow=terms.face_value,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
            )
        )
        return tuple(rows)

    n_periods = len(sched.periods)
    for p in sched.periods:
        yf = year_fraction(
            p.accrual_start,
            p.accrual_end,
            terms.day_count,
            ref_start=p.ref_start if terms.day_count == DayCount.ACT_ACT_ICMA else None,
            ref_end=p.ref_end if terms.day_count == DayCount.ACT_ACT_ICMA else None,
            frequency=terms.frequency if terms.day_count == DayCount.ACT_ACT_ICMA else None,
        )
        coupon = terms.face_value * terms.coupon_rate * yf
        principal = terms.face_value if p.index == n_periods else 0.0
        rows.append(
            CashFlowRow(
                period_index=p.index,
                accrual_start=p.accrual_start,
                accrual_end=p.accrual_end,
                payment_date=p.payment_date,
                year_fraction=yf,
                coupon_amount=coupon,
                principal_amount=principal,
                total_cash_flow=coupon + principal,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
            )
        )
    return tuple(rows)


def accrued_interest(
    terms: BondTermSheet,
    settlement_date: date,
    *,
    schedule: Schedule | None = None,
) -> float:
    """Compute accrued interest on settlement_date in full float64 precision."""
    settle = _require_date(settlement_date, "settlement_date")
    if terms.bond_type == BondType.ZERO or terms.coupon_rate == 0.0:
        return 0.0

    sched = schedule or generate_bond_schedule(terms)
    for p in sched.periods:
        if p.accrual_start <= settle < p.accrual_end:
            if settle == p.accrual_start:
                return 0.0
            yf = year_fraction(
                p.accrual_start,
                settle,
                terms.day_count,
                ref_start=p.ref_start if terms.day_count == DayCount.ACT_ACT_ICMA else None,
                ref_end=p.ref_end if terms.day_count == DayCount.ACT_ACT_ICMA else None,
                frequency=terms.frequency if terms.day_count == DayCount.ACT_ACT_ICMA else None,
            )
            return terms.face_value * terms.coupon_rate * yf
    return 0.0


def _discount_times(
    terms: BondTermSheet,
    future_cfs: tuple[CashFlowRow, ...],
    settlement_date: date,
    comp_freq: int,
) -> np.ndarray:
    """Compute cumulative year-fraction times T_k from settlement_date to each cash flow."""
    if terms.bond_type == BondType.ZERO:
        cf = future_cfs[0]
        if terms.day_count == DayCount.ACT_ACT_ICMA:
            ref_s = _step_months(cf.payment_date, -(12 // comp_freq), terms.end_of_month)
            t = year_fraction(
                settlement_date,
                cf.payment_date,
                terms.day_count,
                ref_start=ref_s,
                ref_end=cf.payment_date,
                frequency=comp_freq,
            )
        else:
            t = year_fraction(settlement_date, cf.payment_date, terms.day_count)
        return np.array([t], dtype=np.float64)

    times = np.empty(len(future_cfs), dtype=np.float64)
    if terms.day_count != DayCount.ACT_ACT_ICMA:
        # First remaining coupon uses (full_period - accrued) so 30/360 settlements on the 31st
        # stay consistent with accrued interest; subsequent periods measure from cf0.payment_date
        # directly to avoid 30/360 non-additivity across intermediate 31st-day rolls (matches QuantLib).
        cf0 = future_cfs[0]
        if settlement_date > cf0.accrual_start:
            t0 = year_fraction(cf0.accrual_start, cf0.payment_date, terms.day_count) - year_fraction(
                cf0.accrual_start, settlement_date, terms.day_count
            )
        else:
            t0 = year_fraction(settlement_date, cf0.payment_date, terms.day_count)
        times[0] = t0
        for idx, cf in enumerate(future_cfs[1:], start=1):
            times[idx] = t0 + year_fraction(cf0.payment_date, cf.payment_date, terms.day_count)
        return times

    # Actual/Actual ICMA is period-dependent and compounds step-by-step using each coupon's reference period.
    prev = settlement_date
    t_cum = 0.0
    for idx, cf in enumerate(future_cfs):
        dt = year_fraction(
            prev,
            cf.payment_date,
            terms.day_count,
            ref_start=cf.ref_start,
            ref_end=cf.ref_end,
            frequency=terms.frequency,
        )
        t_cum += dt
        times[idx] = t_cum
        prev = cf.payment_date
    return times


def _pv_and_deriv(
    amounts: np.ndarray, times: np.ndarray, comp_freq: int, ytm: float
) -> tuple[float, float]:
    """Evaluate dirty price P(y) and analytic derivative dP/dy."""
    base = 1.0 + ytm / comp_freq
    if base <= 0.0:
        raise ValueError(f"Yield {ytm} is outside compounding domain (must be > -{comp_freq})")
    exponents = -comp_freq * times
    dfs = np.power(base, exponents)
    pv = float(np.dot(amounts, dfs))
    dp_dy = float(-np.dot(amounts * times, dfs / base))
    return pv, dp_dy


def price_from_yield(
    terms: BondTermSheet,
    ytm: float,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
) -> PricingResult:
    """Price a fixed or zero-coupon bond from a periodic-compounded YTM."""
    if isinstance(ytm, bool) or not isinstance(ytm, (int, float)) or not math.isfinite(float(ytm)):
        raise ValueError(f"ytm must be a finite number, got {ytm!r}")
    y = float(ytm)

    comp_freq = compounding_frequency or terms.effective_compounding_frequency
    if comp_freq not in (1, 2, 4, 12):
        raise ValueError(f"compounding_frequency must be in (1, 2, 4, 12), got {comp_freq}")
    if 1.0 + y / comp_freq <= 0.0:
        raise ValueError(f"ytm ({y}) must be strictly greater than -{comp_freq}")

    settle = resolve_settlement_date(
        terms, valuation_date=valuation_date, settlement_date=settlement_date
    )
    sched = generate_bond_schedule(terms)
    all_cfs = build_cash_flows(terms, schedule=sched)
    future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
    if not future_cfs:
        raise ValueError(
            f"No remaining cash flows after settlement_date {settle.isoformat()}"
        )

    times = _discount_times(terms, future_cfs, settle, comp_freq)
    amounts = np.array([cf.total_cash_flow for cf in future_cfs], dtype=np.float64)
    dirty, _ = _pv_and_deriv(amounts, times, comp_freq, y)
    accrued = accrued_interest(terms, settle, schedule=sched)
    clean = dirty - accrued

    return PricingResult(
        bond_id=terms.bond_id,
        settlement_date=settle,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        ytm=y,
        compounding_frequency=comp_freq,
        cash_flows=future_cfs,
    )


def yield_to_maturity(
    terms: BondTermSheet,
    *,
    clean_price: float | None = None,
    dirty_price: float | None = None,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Solve for periodic-compounded YTM using Newton-Raphson with bisection fallback."""
    if (clean_price is None) == (dirty_price is None):
        raise ValueError("Provide exactly one of clean_price or dirty_price")

    comp_freq = compounding_frequency or terms.effective_compounding_frequency
    if comp_freq not in (1, 2, 4, 12):
        raise ValueError(f"compounding_frequency must be in (1, 2, 4, 12), got {comp_freq}")

    settle = resolve_settlement_date(
        terms, valuation_date=valuation_date, settlement_date=settlement_date
    )
    sched = generate_bond_schedule(terms)
    all_cfs = build_cash_flows(terms, schedule=sched)
    future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
    if not future_cfs:
        raise SolverConvergenceError("No remaining cash flows after settlement_date")

    accrued = accrued_interest(terms, settle, schedule=sched)
    raw_input = clean_price if clean_price is not None else dirty_price
    if (
        isinstance(raw_input, bool)
        or not isinstance(raw_input, (int, float))
        or not math.isfinite(float(raw_input))
    ):
        raise SolverConvergenceError(f"Price must be a finite number, got {raw_input!r}")

    target_dirty = float(raw_input) + accrued if clean_price is not None else float(raw_input)
    if target_dirty <= 0.0:
        raise SolverConvergenceError(
            f"Target dirty price must be strictly positive, got {target_dirty}"
        )

    times = _discount_times(terms, future_cfs, settle, comp_freq)
    amounts = np.array([cf.total_cash_flow for cf in future_cfs], dtype=np.float64)

    # Establish a valid sign-changing bracket [lo, hi] inside (-comp_freq, +inf).
    lo = max(-comp_freq * 0.99, -0.95)
    for _ in range(60):
        pv_lo, _ = _pv_and_deriv(amounts, times, comp_freq, lo)
        if pv_lo >= target_dirty:
            break
        lo = 0.5 * (-comp_freq + lo)
    else:
        raise SolverConvergenceError("Failed to bracket lower YTM bound")

    hi = 1.0
    for _ in range(40):
        pv_hi, _ = _pv_and_deriv(amounts, times, comp_freq, hi)
        if pv_hi <= target_dirty:
            break
        hi *= 2.0
    else:
        raise SolverConvergenceError("Failed to bracket upper YTM bound")

    scale = max(1.0, terms.face_value, target_dirty)
    guess = terms.coupon_rate if terms.bond_type != BondType.ZERO else 0.05
    y = guess if lo < guess < hi else 0.5 * (lo + hi)

    for _ in range(max_iter):
        pv, dp_dy = _pv_and_deriv(amounts, times, comp_freq, y)
        err = pv - target_dirty
        if abs(err) <= tol * scale:
            return y

        if err > 0.0:
            lo = y
        else:
            hi = y

        if abs(dp_dy) > 1e-18:
            candidate = y - err / dp_dy
        else:
            candidate = 0.5 * (lo + hi)

        # Safeguard: fall back to bisection if Newton escapes (lo, hi).
        if not (lo < candidate < hi):
            candidate = 0.5 * (lo + hi)

        if abs(candidate - y) <= tol * 1e-2:
            pv_c, _ = _pv_and_deriv(amounts, times, comp_freq, candidate)
            if abs(pv_c - target_dirty) <= tol * scale * 100.0:
                return candidate
        y = candidate

    raise SolverConvergenceError(
        f"YTM solver did not converge within {max_iter} iterations"
    )


def price_bond(
    terms: BondTermSheet,
    *,
    ytm: float | None = None,
    clean_price: float | None = None,
    dirty_price: float | None = None,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
) -> PricingResult:
    """Price a bond given either `ytm` OR `clean_price` / `dirty_price`."""
    provided = sum(x is not None for x in (ytm, clean_price, dirty_price))
    if provided != 1:
        raise ValueError("Provide exactly one of ytm, clean_price, or dirty_price")

    if ytm is not None:
        return price_from_yield(
            terms,
            ytm,
            valuation_date=valuation_date,
            settlement_date=settlement_date,
            compounding_frequency=compounding_frequency,
        )

    solved_y = yield_to_maturity(
        terms,
        clean_price=clean_price,
        dirty_price=dirty_price,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
        compounding_frequency=compounding_frequency,
    )
    return price_from_yield(
        terms,
        solved_y,
        valuation_date=valuation_date,
        settlement_date=settlement_date,
        compounding_frequency=compounding_frequency,
    )
