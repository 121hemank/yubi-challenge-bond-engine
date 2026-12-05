"""Bond pricing, accrued interest, YTM, and Z-spread solvers.

Supports:
- Fixed-rate bullet bonds
- Zero-coupon bonds
- Amortising bonds (principal repayments per amortization schedule)
- Floating-rate notes (forward rate projection from ZeroCurve)
- Callable bonds (priced to worst: deterministic minimum across call/maturity
  workouts; NOT option-adjusted / OAS)
"""

from __future__ import annotations

import calendar as py_calendar
import math
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from typing import Any

import numpy as np

from bondengine.curve import ZeroCurve
from bondengine.daycount import DayCount, year_fraction
from bondengine.rounding import round_price, round_rate
from bondengine.schedule import CouponPeriod, Schedule, generate_schedule
from bondengine.termsheet import BondTermSheet, BondType, CallOption


class SolverConvergenceError(ValueError):
    """Raised when a yield or spread root-finding solver fails to converge."""


@dataclass(frozen=True)
class CashFlowRow:
    """Single contractual or projected bond cash flow."""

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
    workout_date: date | None = None
    workout_type: str = "maturity"
    is_option_adjusted: bool = False

    def to_dict(self, *, rounded: bool = True) -> dict[str, Any]:
        p_fmt = round_price if rounded else float
        r_fmt = round_rate if rounded else float
        out: dict[str, Any] = {
            "bond_id": self.bond_id,
            "settlement_date": self.settlement_date.isoformat(),
            "clean_price": p_fmt(self.clean_price),
            "dirty_price": p_fmt(self.dirty_price),
            "accrued_interest": p_fmt(self.accrued_interest),
            "ytm": r_fmt(self.ytm),
            "compounding_frequency": self.compounding_frequency,
            "cash_flows": [cf.to_dict(rounded=rounded) for cf in self.cash_flows],
        }
        if self.workout_date is not None:
            out["workout_date"] = self.workout_date.isoformat()
            out["workout_type"] = self.workout_type
            out["is_option_adjusted"] = self.is_option_adjusted
            if self.workout_type == "call" or not self.is_option_adjusted:
                out["pricing_note"] = "Priced to worst; not option-adjusted"
        return out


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


@lru_cache(maxsize=4096)
def _cached_period_year_fractions(
    sched: Schedule, day_count: DayCount, comp_freq: int, is_zero: bool, end_of_month: bool
) -> tuple[float, ...]:
    """Cache unit period year fractions per immutable (Schedule, DayCount)."""
    if is_zero:
        p = sched.periods[0]
        if day_count == DayCount.ACT_ACT_ICMA:
            ref_s = _step_months(p.accrual_end, -(12 // comp_freq), end_of_month)
            return (
                year_fraction(
                    p.accrual_start,
                    p.accrual_end,
                    day_count,
                    ref_start=ref_s,
                    ref_end=p.accrual_end,
                    frequency=comp_freq,
                ),
            )
        return (year_fraction(p.accrual_start, p.accrual_end, day_count),)

    is_icma = day_count == DayCount.ACT_ACT_ICMA
    return tuple(
        year_fraction(
            p.accrual_start,
            p.accrual_end,
            day_count,
            ref_start=p.ref_start if is_icma else None,
            ref_end=p.ref_end if is_icma else None,
            frequency=sched.frequency if is_icma else None,
        )
        for p in sched.periods
    )


def _period_year_fraction(terms: BondTermSheet, p: CouponPeriod) -> float:
    is_icma = terms.day_count == DayCount.ACT_ACT_ICMA
    return year_fraction(
        p.accrual_start,
        p.accrual_end,
        terms.day_count,
        ref_start=p.ref_start if is_icma else None,
        ref_end=p.ref_end if is_icma else None,
        frequency=terms.frequency if is_icma else None,
    )


def _period_principal_repayments(
    terms: BondTermSheet, sched: Schedule
) -> list[float]:
    """Allocate scheduled principal repayments across coupon periods."""
    n_periods = len(sched.periods)
    if not terms.amortization_schedule:
        principals = [0.0] * n_periods
        principals[-1] = terms.face_value
        return principals

    principals = [0.0] * n_periods
    for step in terms.amortization_schedule:
        matched = False
        for idx, p in enumerate(sched.periods):
            if p.accrual_start < step.date <= p.accrual_end:
                principals[idx] += step.amount
                matched = True
                break
        if not matched:
            # Fallback if accrual_adjusted shifted boundary slightly
            principals[-1] += step.amount
    return principals


def _period_floating_rate(
    terms: BondTermSheet,
    p: CouponPeriod,
    yf_period: float,
    curve: ZeroCurve,
    fixing_rate: float | None,
) -> float:
    """Determine index rate + floating_spread for a floating-rate coupon period."""
    if p.accrual_start < curve.valuation_date:
        index_rate = terms.coupon_rate if fixing_rate is None else float(fixing_rate)
    else:
        df_start = curve.discount_factor(p.accrual_start)
        df_end = curve.discount_factor(p.accrual_end)
        index_rate = (df_start / df_end - 1.0) / yf_period
    return index_rate + terms.floating_spread


def build_cash_flows(
    terms: BondTermSheet,
    *,
    schedule: Schedule | None = None,
    curve: ZeroCurve | None = None,
    fixing_rate: float | None = None,
    call_option: CallOption | None = None,
) -> tuple[CashFlowRow, ...]:
    """Build the full contractual (or forward-projected) cash-flow table."""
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

    if terms.bond_type == BondType.FLOATING and curve is None:
        raise ValueError(
            "Floating-rate bond cash flows require a ZeroCurve for forward rate projection"
        )

    # Truncated schedule if evaluating a specific callable workout.
    if call_option is not None:
        cal = terms.get_calendar()
        call_d = call_option.call_date
        for p in sched.periods:
            if p.accrual_end <= call_d:
                yf = _period_year_fraction(terms, p)
                coupon = terms.face_value * terms.coupon_rate * yf
                principal = call_option.call_price if p.accrual_end == call_d else 0.0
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
                if p.accrual_end == call_d:
                    break
            elif p.accrual_start < call_d < p.accrual_end:
                is_icma = terms.day_count == DayCount.ACT_ACT_ICMA
                yf = year_fraction(
                    p.accrual_start,
                    call_d,
                    terms.day_count,
                    ref_start=p.ref_start if is_icma else None,
                    ref_end=p.ref_end if is_icma else None,
                    frequency=terms.frequency if is_icma else None,
                )
                coupon = terms.face_value * terms.coupon_rate * yf
                pay_d = cal.adjust(call_d, terms.business_day_rule)
                rows.append(
                    CashFlowRow(
                        period_index=p.index,
                        accrual_start=p.accrual_start,
                        accrual_end=call_d,
                        payment_date=pay_d,
                        year_fraction=yf,
                        coupon_amount=coupon,
                        principal_amount=call_option.call_price,
                        total_cash_flow=coupon + call_option.call_price,
                        ref_start=p.ref_start,
                        ref_end=p.ref_end,
                    )
                )
                break
        return tuple(rows)

    principals = _period_principal_repayments(terms, sched)
    yfs = (
        _cached_period_year_fractions(
            sched, terms.day_count, terms.effective_compounding_frequency, False, terms.end_of_month
        )
        if terms.bond_type in (BondType.FIXED, BondType.AMORTISING)
        else tuple(_period_year_fraction(terms, p) for p in sched.periods)
    )
    outstanding = terms.face_value
    for idx, p in enumerate(sched.periods):
        yf = yfs[idx]
        if terms.bond_type == BondType.FLOATING:
            assert curve is not None
            eff_rate = _period_floating_rate(terms, p, yf, curve, fixing_rate)
        else:
            eff_rate = terms.coupon_rate
        coupon = outstanding * eff_rate * yf
        principal = principals[idx]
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
        outstanding -= principal
    return tuple(rows)


def remaining_notional(
    terms: BondTermSheet,
    settlement_date: date,
    *,
    schedule: Schedule | None = None,
) -> float:
    """Return remaining outstanding principal notional as of settlement_date."""
    settle = _require_date(settlement_date, "settlement_date")
    if not terms.amortization_schedule:
        return terms.face_value
    sched = schedule or generate_bond_schedule(terms)
    principals = _period_principal_repayments(terms, sched)
    outstanding = terms.face_value
    for idx, p in enumerate(sched.periods):
        if settle < p.accrual_end:
            return outstanding
        outstanding -= principals[idx]
    return max(0.0, outstanding)


def accrued_interest(
    terms: BondTermSheet,
    settlement_date: date,
    *,
    schedule: Schedule | None = None,
    curve: ZeroCurve | None = None,
    fixing_rate: float | None = None,
) -> float:
    """Compute accrued interest on settlement_date in full float64 precision."""
    settle = _require_date(settlement_date, "settlement_date")
    if terms.bond_type == BondType.ZERO:
        return 0.0
    if terms.bond_type != BondType.FLOATING and terms.coupon_rate == 0.0:
        return 0.0

    sched = schedule or generate_bond_schedule(terms)
    principals = _period_principal_repayments(terms, sched)
    outstanding = terms.face_value
    is_icma = terms.day_count == DayCount.ACT_ACT_ICMA

    for idx, p in enumerate(sched.periods):
        if p.accrual_start <= settle < p.accrual_end:
            if settle == p.accrual_start:
                return 0.0
            yf_accrued = year_fraction(
                p.accrual_start,
                settle,
                terms.day_count,
                ref_start=p.ref_start if is_icma else None,
                ref_end=p.ref_end if is_icma else None,
                frequency=terms.frequency if is_icma else None,
            )
            if terms.bond_type == BondType.FLOATING:
                if fixing_rate is not None:
                    eff_rate = float(fixing_rate) + terms.floating_spread
                elif curve is not None and p.accrual_start >= curve.valuation_date:
                    yf_full = _period_year_fraction(terms, p)
                    eff_rate = _period_floating_rate(terms, p, yf_full, curve, fixing_rate)
                else:
                    eff_rate = terms.coupon_rate + terms.floating_spread
            else:
                eff_rate = terms.coupon_rate
            return outstanding * eff_rate * yf_accrued
        outstanding -= principals[idx]
    return 0.0


@lru_cache(maxsize=8192)
def _cached_schedule_discount_times(
    sched: Schedule,
    day_count: DayCount,
    settlement_date: date,
    comp_freq: int,
    is_zero: bool,
    end_of_month: bool,
) -> tuple[tuple[int, ...], np.ndarray]:
    """Cache future period indices and cumulative discount times per (Schedule, DayCount, settle)."""
    future_indices = tuple(
        idx for idx, p in enumerate(sched.periods) if p.payment_date > settlement_date
    )
    if not future_indices:
        empty = np.empty(0, dtype=np.float64)
        empty.setflags(write=False)
        return (), empty

    if is_zero:
        p0 = sched.periods[future_indices[0]]
        if day_count == DayCount.ACT_ACT_ICMA:
            ref_s = _step_months(p0.payment_date, -(12 // comp_freq), end_of_month)
            t = year_fraction(
                settlement_date,
                p0.payment_date,
                day_count,
                ref_start=ref_s,
                ref_end=p0.payment_date,
                frequency=comp_freq,
            )
        else:
            t = year_fraction(settlement_date, p0.payment_date, day_count)
        arr = np.array([t], dtype=np.float64)
        arr.setflags(write=False)
        return future_indices, arr

    times = np.empty(len(future_indices), dtype=np.float64)
    if day_count != DayCount.ACT_ACT_ICMA:
        p0 = sched.periods[future_indices[0]]
        anchor = p0.accrual_start if settlement_date >= p0.accrual_start else settlement_date
        accrued_yf = (
            year_fraction(anchor, settlement_date, day_count)
            if settlement_date > anchor
            else 0.0
        )
        for out_i, p_idx in enumerate(future_indices):
            p = sched.periods[p_idx]
            times[out_i] = year_fraction(anchor, p.payment_date, day_count) - accrued_yf
        times.setflags(write=False)
        return future_indices, times

    prev = settlement_date
    t_cum = 0.0
    for out_i, p_idx in enumerate(future_indices):
        p = sched.periods[p_idx]
        dt = year_fraction(
            prev,
            p.payment_date,
            day_count,
            ref_start=p.ref_start,
            ref_end=p.ref_end,
            frequency=sched.frequency,
        )
        t_cum += dt
        times[out_i] = t_cum
        prev = p.payment_date
    times.setflags(write=False)
    return future_indices, times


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
        # Measure from the active period's accrual_start minus accrued fraction so 30/360
        # stays consistent with accrued interest on 31st-day settlements and unaffected by
        # intermediate 31st-day payment rolls (matches QuantLib CashFlows::npv).
        cf0 = future_cfs[0]
        anchor = cf0.accrual_start if settlement_date >= cf0.accrual_start else settlement_date
        accrued_yf = (
            year_fraction(anchor, settlement_date, terms.day_count)
            if settlement_date > anchor
            else 0.0
        )
        for idx, cf in enumerate(future_cfs):
            times[idx] = year_fraction(anchor, cf.payment_date, terms.day_count) - accrued_yf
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


def _solve_ytm_for_cash_flows(
    terms: BondTermSheet,
    future_cfs: tuple[CashFlowRow, ...],
    settle: date,
    target_dirty: float,
    comp_freq: int,
    *,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    times = _discount_times(terms, future_cfs, settle, comp_freq)
    amounts = np.array([cf.total_cash_flow for cf in future_cfs], dtype=np.float64)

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


def _callable_workouts(
    terms: BondTermSheet, settle: date, sched: Schedule
) -> list[tuple[date, str, CallOption | None]]:
    """Return remaining workout candidates [(workout_date, workout_type, call_option)]."""
    workouts: list[tuple[date, str, CallOption | None]] = [
        (terms.maturity_date, "maturity", None)
    ]
    for opt in terms.call_schedule:
        if opt.call_date > settle:
            # Verify at least one cash flow occurs after settlement for this call
            cal_pay = terms.get_calendar().adjust(opt.call_date, terms.business_day_rule)
            if cal_pay > settle:
                workouts.append((opt.call_date, "call", opt))
    return workouts


def price_from_yield(
    terms: BondTermSheet,
    ytm: float,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
) -> PricingResult:
    """Price a bond from a periodic-compounded YTM.

    Callable bonds are priced to worst (minimum clean price across maturity and all
    remaining call dates; not option-adjusted). Floating-rate bonds require a curve
    via `price_from_curve`.
    """
    if terms.bond_type == BondType.FLOATING:
        raise ValueError(
            "Floating-rate bonds require a ZeroCurve for forward projection; use price_from_curve()"
        )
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
    accrued = accrued_interest(terms, settle, schedule=sched)

    if terms.bond_type == BondType.CALLABLE:
        best: PricingResult | None = None
        for w_date, w_type, call_opt in _callable_workouts(terms, settle, sched):
            all_cfs = build_cash_flows(terms, schedule=sched, call_option=call_opt)
            future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
            if not future_cfs:
                continue
            times = _discount_times(terms, future_cfs, settle, comp_freq)
            amounts = np.array([cf.total_cash_flow for cf in future_cfs], dtype=np.float64)
            dirty, _ = _pv_and_deriv(amounts, times, comp_freq, y)
            clean = dirty - accrued
            candidate = PricingResult(
                bond_id=terms.bond_id,
                settlement_date=settle,
                clean_price=clean,
                dirty_price=dirty,
                accrued_interest=accrued,
                ytm=y,
                compounding_frequency=comp_freq,
                cash_flows=future_cfs,
                workout_date=w_date,
                workout_type=w_type,
                is_option_adjusted=False,
            )
            if best is None or candidate.clean_price < best.clean_price:
                best = candidate
        if best is None:
            raise ValueError(f"No remaining cash flows after settlement_date {settle.isoformat()}")
        return best

    all_cfs = build_cash_flows(terms, schedule=sched)
    if terms.bond_type in (BondType.FIXED, BondType.ZERO):
        future_indices, times = _cached_schedule_discount_times(
            sched,
            terms.day_count,
            settle,
            comp_freq,
            terms.bond_type == BondType.ZERO,
            terms.end_of_month,
        )
        if not future_indices:
            raise ValueError(
                f"No remaining cash flows after settlement_date {settle.isoformat()}"
            )
        future_cfs = tuple(all_cfs[i] for i in future_indices)
    else:
        future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
        if not future_cfs:
            raise ValueError(
                f"No remaining cash flows after settlement_date {settle.isoformat()}"
            )
        times = _discount_times(terms, future_cfs, settle, comp_freq)

    amounts = np.array([cf.total_cash_flow for cf in future_cfs], dtype=np.float64)
    dirty, _ = _pv_and_deriv(amounts, times, comp_freq, y)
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
    """Solve for periodic-compounded YTM (or Yield-to-Worst for callable bonds)."""
    if terms.bond_type == BondType.FLOATING:
        raise ValueError(
            "Floating-rate bonds require a ZeroCurve for forward cash-flow projection"
        )
    if (clean_price is None) == (dirty_price is None):
        raise ValueError("Provide exactly one of clean_price or dirty_price")

    comp_freq = compounding_frequency or terms.effective_compounding_frequency
    if comp_freq not in (1, 2, 4, 12):
        raise ValueError(f"compounding_frequency must be in (1, 2, 4, 12), got {comp_freq}")

    settle = resolve_settlement_date(
        terms, valuation_date=valuation_date, settlement_date=settlement_date
    )
    sched = generate_bond_schedule(terms)
    accrued = accrued_interest(terms, settle, schedule=sched)

    raw_input = clean_price if clean_price is not None else dirty_price
    if (
        isinstance(raw_input, bool)
        or not isinstance(raw_input, (int, float))
        or not math.isfinite(float(raw_input))
    ):
        raise SolverConvergenceError(f"Price must be a finite number, got {raw_input!r}")

    if float(raw_input) <= 0.0:
        label = "clean_price" if clean_price is not None else "dirty_price"
        raise SolverConvergenceError(
            f"{label} must be strictly positive, got {raw_input}"
        )

    target_dirty = float(raw_input) + accrued if clean_price is not None else float(raw_input)
    if target_dirty <= 0.0:
        raise SolverConvergenceError(
            f"Target dirty price must be strictly positive, got {target_dirty}"
        )

    if terms.bond_type == BondType.CALLABLE:
        yields: list[float] = []
        for _, _, call_opt in _callable_workouts(terms, settle, sched):
            all_cfs = build_cash_flows(terms, schedule=sched, call_option=call_opt)
            future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
            if not future_cfs:
                continue
            yields.append(
                _solve_ytm_for_cash_flows(
                    terms,
                    future_cfs,
                    settle,
                    target_dirty,
                    comp_freq,
                    tol=tol,
                    max_iter=max_iter,
                )
            )
        if not yields:
            raise SolverConvergenceError("No remaining cash flows after settlement_date")
        return min(yields)

    all_cfs = build_cash_flows(terms, schedule=sched)
    future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
    if not future_cfs:
        raise SolverConvergenceError("No remaining cash flows after settlement_date")

    return _solve_ytm_for_cash_flows(
        terms,
        future_cfs,
        settle,
        target_dirty,
        comp_freq,
        tol=tol,
        max_iter=max_iter,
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
    if terms.bond_type != BondType.CALLABLE:
        return price_from_yield(
            terms,
            solved_y,
            valuation_date=valuation_date,
            settlement_date=settlement_date,
            compounding_frequency=compounding_frequency,
        )

    # For callable bonds, pick the exact workout that matches solved_y (YTW).
    settle = resolve_settlement_date(
        terms, valuation_date=valuation_date, settlement_date=settlement_date
    )
    comp_freq = compounding_frequency or terms.effective_compounding_frequency
    sched = generate_bond_schedule(terms)
    accrued = accrued_interest(terms, settle, schedule=sched)
    target_dirty = (
        float(clean_price) + accrued if clean_price is not None else float(dirty_price)  # type: ignore[arg-type]
    )

    best_res: PricingResult | None = None
    best_diff = float("inf")
    for w_date, w_type, call_opt in _callable_workouts(terms, settle, sched):
        all_cfs = build_cash_flows(terms, schedule=sched, call_option=call_opt)
        future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
        if not future_cfs:
            continue
        times = _discount_times(terms, future_cfs, settle, comp_freq)
        amounts = np.array([cf.total_cash_flow for cf in future_cfs], dtype=np.float64)
        dirty, _ = _pv_and_deriv(amounts, times, comp_freq, solved_y)
        diff = abs(dirty - target_dirty)
        if diff < best_diff:
            best_diff = diff
            best_res = PricingResult(
                bond_id=terms.bond_id,
                settlement_date=settle,
                clean_price=dirty - accrued,
                dirty_price=dirty,
                accrued_interest=accrued,
                ytm=solved_y,
                compounding_frequency=comp_freq,
                cash_flows=future_cfs,
                workout_date=w_date,
                workout_type=w_type,
                is_option_adjusted=False,
            )
    assert best_res is not None
    return best_res


def _curve_pv_and_deriv(
    amounts: np.ndarray,
    base_dfs: np.ndarray,
    t_from_settle: np.ndarray,
    z: float,
    compounding: int,
) -> tuple[float, float]:
    """Dirty price and dP/dz on a curve with spread `z` (continuous if compounding=0)."""
    if compounding == 0:
        spread_dfs = np.exp(-z * t_from_settle)
        dfs = base_dfs * spread_dfs
        pv = float(np.dot(amounts, dfs))
        dp_dz = float(-np.dot(amounts * t_from_settle, dfs))
        return pv, dp_dz
    if compounding in (1, 2, 4, 12):
        # Add periodic spread z directly to the curve's f-compounded zero rate r_f(t):
        # DF_shifted(t) = (1 + (r_f(t) + z) / f)^(-f*t) = (base_df^(-1/(f*t)) + z / f)^(-f*t).
        inv_exp = -1.0 / (compounding * t_from_settle)
        shifted_base = np.power(base_dfs, inv_exp) + z / compounding
        if np.any(shifted_base <= 0.0):
            raise ValueError(f"Spread {z} produces non-positive compounding factor")
        dfs = np.power(shifted_base, -compounding * t_from_settle)
        pv = float(np.dot(amounts, dfs))
        dp_dz = float(-np.dot(amounts * t_from_settle, dfs / shifted_base))
        return pv, dp_dz
    raise ValueError(f"compounding must be 0 or in (1, 2, 4, 12), got {compounding}")


def _solve_z_for_cash_flows(
    terms: BondTermSheet,
    future_cfs: tuple[CashFlowRow, ...],
    curve: ZeroCurve,
    settle: date,
    target_dirty: float,
    compounding: int,
    *,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    t_settle = curve.time_from_date(settle)
    df_settle = curve.discount_factor(t_settle)
    cf_curve_times = np.array(
        [curve.time_from_date(cf.payment_date) for cf in future_cfs], dtype=np.float64
    )
    base_dfs = curve.discount_factors_at(cf_curve_times) / df_settle
    t_from_settle = cf_curve_times - t_settle
    amounts = np.array([cf.total_cash_flow for cf in future_cfs], dtype=np.float64)

    if compounding == 0:
        lo = -0.5
        lo_limit = float("-inf")
    else:
        min_r_over_f = float(np.min(np.power(base_dfs, -1.0 / (compounding * t_from_settle))))
        lo_limit = -compounding * min_r_over_f
        lo = max(lo_limit * 0.9, -0.5)

    for _ in range(50):
        pv_lo, _ = _curve_pv_and_deriv(amounts, base_dfs, t_from_settle, lo, compounding)
        if pv_lo >= target_dirty:
            break
        lo = lo - 0.5 if compounding == 0 else 0.5 * (lo_limit + lo)
    else:
        raise SolverConvergenceError("Failed to bracket lower Z-spread bound")

    hi = 0.5
    for _ in range(40):
        pv_hi, _ = _curve_pv_and_deriv(amounts, base_dfs, t_from_settle, hi, compounding)
        if pv_hi <= target_dirty:
            break
        hi *= 2.0
    else:
        raise SolverConvergenceError("Failed to bracket upper Z-spread bound")

    scale = max(1.0, terms.face_value, target_dirty)
    z = 0.0 if lo < 0.0 < hi else 0.5 * (lo + hi)

    for _ in range(max_iter):
        pv, dp_dz = _curve_pv_and_deriv(amounts, base_dfs, t_from_settle, z, compounding)
        err = pv - target_dirty
        if abs(err) <= tol * scale:
            return z

        if err > 0.0:
            lo = z
        else:
            hi = z

        if abs(dp_dz) > 1e-18:
            candidate = z - err / dp_dz
        else:
            candidate = 0.5 * (lo + hi)

        if not (lo < candidate < hi):
            candidate = 0.5 * (lo + hi)

        if abs(candidate - z) <= tol * 1e-2:
            pv_c, _ = _curve_pv_and_deriv(amounts, base_dfs, t_from_settle, candidate, compounding)
            if abs(pv_c - target_dirty) <= tol * scale * 100.0:
                return candidate
        z = candidate

    raise SolverConvergenceError(
        f"Z-spread solver did not converge within {max_iter} iterations"
    )


def price_from_curve(
    terms: BondTermSheet,
    curve: ZeroCurve,
    *,
    z_spread_value: float = 0.0,
    spread_compounding: int = 0,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_frequency: int | None = None,
    fixing_rate: float | None = None,
) -> PricingResult:
    """Price any supported bond type by discounting cash flows off a ZeroCurve.

    Floating-rate bonds project future index rates from `curve` (and use `fixing_rate`
    or `terms.coupon_rate` for an already-reset active period). Callable bonds are
    priced to worst across call dates and maturity (NOT option-adjusted).
    """
    if valuation_date is None and settlement_date is None:
        valuation_date = curve.valuation_date
    settle = resolve_settlement_date(
        terms, valuation_date=valuation_date, settlement_date=settlement_date
    )
    if settle < curve.valuation_date:
        raise ValueError(
            f"settlement_date ({settle.isoformat()}) cannot be before curve.valuation_date ({curve.valuation_date.isoformat()})"
        )

    sched = generate_bond_schedule(terms)
    comp_freq = compounding_frequency or terms.effective_compounding_frequency
    accrued = accrued_interest(
        terms, settle, schedule=sched, curve=curve, fixing_rate=fixing_rate
    )
    t_settle = curve.time_from_date(settle)
    df_settle = curve.discount_factor(t_settle)

    def _price_workout(
        future_cfs: tuple[CashFlowRow, ...],
        w_date: date | None = None,
        w_type: str = "maturity",
    ) -> PricingResult:
        cf_curve_times = np.array(
            [curve.time_from_date(cf.payment_date) for cf in future_cfs], dtype=np.float64
        )
        base_dfs = curve.discount_factors_at(cf_curve_times) / df_settle
        t_from_settle = cf_curve_times - t_settle
        amounts = np.array([cf.total_cash_flow for cf in future_cfs], dtype=np.float64)
        dirty, _ = _curve_pv_and_deriv(
            amounts, base_dfs, t_from_settle, float(z_spread_value), spread_compounding
        )
        clean = dirty - accrued
        ytm_val = _solve_ytm_for_cash_flows(
            terms, future_cfs, settle, dirty, comp_freq
        )
        return PricingResult(
            bond_id=terms.bond_id,
            settlement_date=settle,
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            ytm=ytm_val,
            compounding_frequency=comp_freq,
            cash_flows=future_cfs,
            workout_date=w_date,
            workout_type=w_type,
            is_option_adjusted=False,
        )

    if terms.bond_type == BondType.CALLABLE:
        best: PricingResult | None = None
        for w_date, w_type, call_opt in _callable_workouts(terms, settle, sched):
            all_cfs = build_cash_flows(terms, schedule=sched, call_option=call_opt)
            future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
            if not future_cfs:
                continue
            cand = _price_workout(future_cfs, w_date=w_date, w_type=w_type)
            if best is None or cand.clean_price < best.clean_price:
                best = cand
        if best is None:
            raise ValueError(f"No remaining cash flows after settlement_date {settle.isoformat()}")
        return best

    all_cfs = build_cash_flows(
        terms, schedule=sched, curve=curve, fixing_rate=fixing_rate
    )
    future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
    if not future_cfs:
        raise ValueError(f"No remaining cash flows after settlement_date {settle.isoformat()}")
    return _price_workout(future_cfs)


def z_spread(
    terms: BondTermSheet,
    curve: ZeroCurve,
    *,
    clean_price: float | None = None,
    dirty_price: float | None = None,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding: int = 0,
    fixing_rate: float | None = None,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Solve for the constant Z-spread (or Z-spread to worst for callable bonds)."""
    if (clean_price is None) == (dirty_price is None):
        raise ValueError("Provide exactly one of clean_price or dirty_price")
    if compounding not in (0, 1, 2, 4, 12):
        raise ValueError(f"compounding must be 0 or in (1, 2, 4, 12), got {compounding}")

    if valuation_date is None and settlement_date is None:
        valuation_date = curve.valuation_date
    settle = resolve_settlement_date(
        terms, valuation_date=valuation_date, settlement_date=settlement_date
    )
    if settle < curve.valuation_date:
        raise ValueError(
            f"settlement_date ({settle.isoformat()}) cannot be before curve.valuation_date ({curve.valuation_date.isoformat()})"
        )

    sched = generate_bond_schedule(terms)
    accrued = accrued_interest(
        terms, settle, schedule=sched, curve=curve, fixing_rate=fixing_rate
    )
    raw_input = clean_price if clean_price is not None else dirty_price
    if (
        isinstance(raw_input, bool)
        or not isinstance(raw_input, (int, float))
        or not math.isfinite(float(raw_input))
    ):
        raise SolverConvergenceError(f"Price must be a finite number, got {raw_input!r}")

    if float(raw_input) <= 0.0:
        label = "clean_price" if clean_price is not None else "dirty_price"
        raise SolverConvergenceError(
            f"{label} must be strictly positive, got {raw_input}"
        )

    target_dirty = float(raw_input) + accrued if clean_price is not None else float(raw_input)
    if target_dirty <= 0.0:
        raise SolverConvergenceError(
            f"Target dirty price must be strictly positive, got {target_dirty}"
        )

    if terms.bond_type == BondType.CALLABLE:
        spreads: list[float] = []
        for _, _, call_opt in _callable_workouts(terms, settle, sched):
            all_cfs = build_cash_flows(terms, schedule=sched, call_option=call_opt)
            future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
            if not future_cfs:
                continue
            spreads.append(
                _solve_z_for_cash_flows(
                    terms,
                    future_cfs,
                    curve,
                    settle,
                    target_dirty,
                    compounding,
                    tol=tol,
                    max_iter=max_iter,
                )
            )
        if not spreads:
            raise SolverConvergenceError("No remaining cash flows after settlement_date")
        return min(spreads)

    all_cfs = build_cash_flows(
        terms, schedule=sched, curve=curve, fixing_rate=fixing_rate
    )
    future_cfs = tuple(cf for cf in all_cfs if cf.payment_date > settle)
    if not future_cfs:
        raise SolverConvergenceError("No remaining cash flows after settlement_date")

    return _solve_z_for_cash_flows(
        terms,
        future_cfs,
        curve,
        settle,
        target_dirty,
        compounding,
        tol=tol,
        max_iter=max_iter,
    )


def price_batch(
    items: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    default_curve: ZeroCurve | None = None,
    default_valuation_date: date | None = None,
    include_cash_flows: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically price a sequence of bond valuation requests.

    Each item is a dict with `term_sheet` (BondTermSheet or dict) plus one
    pricing specification (`ytm`, `clean_price`, `dirty_price`, or curve mode
    using `default_curve` / `item["curve"]` and optional `z_spread`).
    """
    results: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Batch item {idx} must be a dict")
        raw_ts = item.get("term_sheet", item)
        terms = (
            raw_ts
            if isinstance(raw_ts, BondTermSheet)
            else BondTermSheet.from_dict(raw_ts)
        )

        val_date = (
            date.fromisoformat(item["valuation_date"])
            if item.get("valuation_date") is not None
            else default_valuation_date
        )
        settle_date = (
            date.fromisoformat(item["settlement_date"])
            if item.get("settlement_date") is not None
            else None
        )
        if settle_date is not None:
            val_date = None

        curve = default_curve
        if item.get("curve") is not None:
            raw_c = item["curve"]
            curve = raw_c if isinstance(raw_c, ZeroCurve) else ZeroCurve.from_dict(raw_c)

        fixing_rate = (
            float(item["fixing_rate"]) if item.get("fixing_rate") is not None else None
        )

        computed_z: float | None = None
        if item.get("ytm") is not None:
            priced = price_from_yield(
                terms,
                float(item["ytm"]),
                valuation_date=val_date,
                settlement_date=settle_date,
            )
            if curve is not None:
                computed_z = z_spread(
                    terms,
                    curve,
                    dirty_price=priced.dirty_price,
                    settlement_date=priced.settlement_date,
                    fixing_rate=fixing_rate,
                )
        elif item.get("clean_price") is not None or item.get("dirty_price") is not None:
            cp = float(item["clean_price"]) if item.get("clean_price") is not None else None
            dp = float(item["dirty_price"]) if item.get("dirty_price") is not None else None
            if terms.bond_type == BondType.FLOATING:
                if curve is None:
                    raise ValueError(f"Batch item {idx} ({terms.bond_id}): floating bond requires a curve")
                computed_z = z_spread(
                    terms,
                    curve,
                    clean_price=cp,
                    dirty_price=dp,
                    valuation_date=val_date,
                    settlement_date=settle_date,
                    fixing_rate=fixing_rate,
                )
                priced = price_from_curve(
                    terms,
                    curve,
                    z_spread_value=computed_z,
                    valuation_date=val_date,
                    settlement_date=settle_date,
                    fixing_rate=fixing_rate,
                )
            else:
                priced = price_bond(
                    terms,
                    clean_price=cp,
                    dirty_price=dp,
                    valuation_date=val_date,
                    settlement_date=settle_date,
                )
                if curve is not None:
                    computed_z = z_spread(
                        terms,
                        curve,
                        dirty_price=priced.dirty_price,
                        settlement_date=priced.settlement_date,
                    )
        elif curve is not None:
            z_in = float(item.get("z_spread", 0.0))
            priced = price_from_curve(
                terms,
                curve,
                z_spread_value=z_in,
                valuation_date=val_date,
                settlement_date=settle_date,
                fixing_rate=fixing_rate,
            )
            computed_z = z_in
        else:
            raise ValueError(
                f"Batch item {idx} ({terms.bond_id}) must supply ytm, clean_price, dirty_price, or a curve"
            )

        row = priced.to_dict(rounded=True)
        row["bond_type"] = terms.bond_type.value
        if computed_z is not None:
            row["z_spread"] = round_rate(computed_z)
        if not include_cash_flows:
            row.pop("cash_flows", None)
        results.append(row)
    return results


def price_yield_batch_vectorized(
    terms_list: list[BondTermSheet] | tuple[BondTermSheet, ...],
    ytms: np.ndarray | list[float],
    *,
    settlement_date: date,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batch pricing for fixed and zero-coupon bonds at a shared settlement date.

    Groups bonds by (Schedule, DayCount, comp_freq), builds a 2D cash-flow matrix per
    group, and discounts all bonds in each group in a single NumPy broadcast.
    Returns `(clean_prices, dirty_prices, accrued_interests)` in `float64`.
    """
    settle = _require_date(settlement_date, "settlement_date")
    y_arr = np.asarray(ytms, dtype=np.float64)
    n = len(terms_list)
    if len(y_arr) != n:
        raise ValueError("terms_list and ytms must have equal length")

    clean_out = np.empty(n, dtype=np.float64)
    dirty_out = np.empty(n, dtype=np.float64)
    accrued_out = np.empty(n, dtype=np.float64)

    groups: dict[tuple[Schedule, DayCount, int, bool, bool], list[int]] = {}
    for idx, terms in enumerate(terms_list):
        if terms.bond_type not in (BondType.FIXED, BondType.ZERO):
            res = price_from_yield(terms, float(y_arr[idx]), settlement_date=settle)
            clean_out[idx] = res.clean_price
            dirty_out[idx] = res.dirty_price
            accrued_out[idx] = res.accrued_interest
            continue
        if settle < terms.issue_date or settle >= terms.maturity_date:
            raise ValueError(
                f"settlement_date ({settle.isoformat()}) outside ({terms.issue_date}, {terms.maturity_date}) for {terms.bond_id}"
            )
        sched = generate_bond_schedule(terms)
        comp_freq = terms.effective_compounding_frequency
        key = (sched, terms.day_count, comp_freq, terms.bond_type == BondType.ZERO, terms.end_of_month)
        groups.setdefault(key, []).append(idx)

    for (sched, dc, comp_freq, is_zero, eom), indices in groups.items():
        future_indices, times = _cached_schedule_discount_times(
            sched, dc, settle, comp_freq, is_zero, eom
        )
        if not future_indices:
            raise ValueError(f"No remaining cash flows after {settle.isoformat()}")

        yfs = _cached_period_year_fractions(sched, dc, comp_freq, is_zero, eom)
        future_yfs = np.array([yfs[i] for i in future_indices], dtype=np.float64)

        # Compute accrued factor per unit (face_value * coupon_rate) once for the group.
        acc_factor = 0.0
        if not is_zero:
            is_icma = dc == DayCount.ACT_ACT_ICMA
            for p in sched.periods:
                if p.accrual_start <= settle < p.accrual_end:
                    if settle > p.accrual_start:
                        acc_factor = year_fraction(
                            p.accrual_start,
                            settle,
                            dc,
                            ref_start=p.ref_start if is_icma else None,
                            ref_end=p.ref_end if is_icma else None,
                            frequency=sched.frequency if is_icma else None,
                        )
                    break

        idx_arr = np.asarray(indices, dtype=np.intp)
        faces = np.array([terms_list[i].face_value for i in indices], dtype=np.float64)
        coupons = np.array([terms_list[i].coupon_rate for i in indices], dtype=np.float64)
        g_y = y_arr[idx_arr]

        base = 1.0 + g_y / comp_freq
        if np.any(base <= 0.0):
            raise ValueError(f"Yield must be > -{comp_freq}")

        # 2D discount matrix: shape (group_size, n_future_cfs)
        df_mat = np.power(base[:, None], -comp_freq * times[None, :])
        # Cash flow matrix: (faces * coupons)[:, None] * future_yfs[None, :] + face on final period
        cf_mat = (faces * coupons)[:, None] * future_yfs[None, :]
        cf_mat[:, -1] += faces

        dirty_grp = np.einsum("ij,ij->i", cf_mat, df_mat)
        accrued_grp = faces * coupons * acc_factor
        clean_grp = dirty_grp - accrued_grp

        dirty_out[idx_arr] = dirty_grp
        accrued_out[idx_arr] = accrued_grp
        clean_out[idx_arr] = clean_grp

    return clean_out, dirty_out, accrued_out
