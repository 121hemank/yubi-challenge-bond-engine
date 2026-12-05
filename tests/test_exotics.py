"""Tests for amortising, floating-rate, and callable (price-to-worst) bonds."""

from __future__ import annotations

from datetime import date

import QuantLib as ql
import pytest

from bondengine.calendars import BusinessDayConvention
from bondengine.curve import ZeroCurve
from bondengine.daycount import DayCount
from bondengine.pricing import (
    build_cash_flows,
    price_bond,
    price_from_curve,
    price_from_yield,
    remaining_notional,
    yield_to_maturity,
    z_spread,
)
from bondengine.risk import compute_risk_metrics, finite_difference_risk, key_rate_durations
from bondengine.termsheet import (
    AmortizationStep,
    BondTermSheet,
    BondType,
    CallOption,
    RedemptionType,
)


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def test_amortising_bond_cash_flows_risk_and_quantlib_parity() -> None:
    terms = BondTermSheet(
        bond_id="AMORT-3Y",
        bond_type=BondType.AMORTISING,
        face_value=100.0,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=0.06,
        frequency=1,
        day_count=DayCount.THIRTY_360_BOND,
        business_day_rule=BusinessDayConvention.UNADJUSTED,
        calendar="WEEKENDS",
        settlement_lag=0,
        redemption_type=RedemptionType.AMORTISING,
        amortization_schedule=(
            AmortizationStep(date=date(2025, 1, 15), amount=30.0),
            AmortizationStep(date=date(2026, 1, 15), amount=30.0),
            AmortizationStep(date=date(2027, 1, 15), amount=40.0),
        ),
    )

    all_cfs = build_cash_flows(terms)
    assert sum(cf.principal_amount for cf in all_cfs) == pytest.approx(100.0, abs=1e-12)
    assert [cf.coupon_amount for cf in all_cfs] == pytest.approx([6.0, 4.2, 2.4], abs=1e-12)

    # Mid-period settlement after first 30.0 principal repayment -> remaining notional = 70.0
    settle = date(2025, 7, 15)
    rem = remaining_notional(terms, settle)
    assert rem == pytest.approx(70.0, abs=1e-12)

    res = price_from_yield(terms, 0.05, settlement_date=settle)
    assert res.accrued_interest == pytest.approx(70.0 * 0.06 * 0.5, abs=1e-12)
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)

    # Round-trip YTM
    y_back = yield_to_maturity(terms, clean_price=res.clean_price, settlement_date=settle)
    assert y_back == pytest.approx(0.05, abs=1e-11)

    # Analytic vs finite-difference risk
    risk = compute_risk_metrics(terms, 0.05, settlement_date=settle)
    fd = finite_difference_risk(terms, 0.05, bump_bp=0.5, settlement_date=settle)
    assert risk.modified_duration == pytest.approx(fd["modified_duration"], abs=1e-6)
    assert risk.convexity == pytest.approx(fd["convexity"], abs=1e-4)
    assert risk.dv01 == pytest.approx(fd["dv01"], abs=1e-6)

    # QuantLib parity (QuantLib quotes amortising clean/dirty/accrued per 100 of remaining notional)
    ql_sched = ql.Schedule(
        _to_ql_date(terms.issue_date),
        _to_ql_date(terms.maturity_date),
        ql.Period(ql.Annual),
        ql.WeekendsOnly(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_dc = ql.Thirty360(ql.Thirty360.BondBasis)
    ql_bond = ql.AmortizingFixedRateBond(
        0, [100.0, 70.0, 40.0], ql_sched, [0.06], ql_dc, ql.Unadjusted
    )
    ql_settle = _to_ql_date(settle)
    factor = rem / terms.face_value
    assert res.accrued_interest == pytest.approx(ql_bond.accruedAmount(ql_settle) * factor, abs=1e-10)
    assert res.dirty_price == pytest.approx(
        ql_bond.dirtyPrice(0.05, ql_dc, ql.Compounded, ql.Annual, ql_settle) * factor, abs=1e-10
    )
    assert res.clean_price == pytest.approx(
        ql_bond.cleanPrice(0.05, ql_dc, ql.Compounded, ql.Annual, ql_settle) * factor, abs=1e-10
    )


def test_floating_rate_note_forward_projection_and_par_invariant() -> None:
    val = date(2024, 1, 15)
    curve = ZeroCurve.bootstrap_par_curve(
        val,
        pillars=["6M", "1Y", "2Y", "3Y", "5Y"],
        par_rates=[0.042, 0.044, 0.046, 0.048, 0.050],
        frequency=2,
        day_count=DayCount.ACT_365_FIXED,
    )

    # Zero-spread unseasoned FRN with unadjusted dates prices at exact par on issue/reset date
    frn_par = BondTermSheet(
        bond_id="FRN-PAR",
        bond_type=BondType.FLOATING,
        face_value=100.0,
        issue_date=val,
        maturity_date=date(2027, 1, 15),
        coupon_rate=0.0,
        floating_spread=0.0,
        frequency=2,
        day_count=DayCount.ACT_365_FIXED,
        business_day_rule=BusinessDayConvention.UNADJUSTED,
        calendar="NONE",
        settlement_lag=0,
    )
    res_par = price_from_curve(frn_par, curve, settlement_date=val)
    assert res_par.accrued_interest == 0.0
    assert res_par.clean_price == pytest.approx(100.0, abs=1e-11)
    assert res_par.dirty_price == pytest.approx(100.0, abs=1e-11)

    # Zero-spread FRN on reset date has near-zero duration to parallel rate shifts
    krd = key_rate_durations(frn_par, curve, key_tenors=(0.5, 1.0, 2.0, 3.0, 5.0))
    assert abs(krd.effective_duration) < 1e-4

    # Positive spread FRN priced mid-period with an explicit fixing_rate
    frn_spread = BondTermSheet(
        bond_id="FRN-SPREAD",
        bond_type=BondType.FLOATING,
        face_value=100.0,
        issue_date=date(2023, 7, 15),
        maturity_date=date(2027, 7, 15),
        coupon_rate=0.045,  # fallback fixing
        floating_spread=0.015,  # +150 bps
        frequency=2,
        day_count=DayCount.ACT_365_FIXED,
        business_day_rule=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar="WEEKENDS",
        settlement_lag=0,
    )
    res_sp = price_from_curve(frn_spread, curve, settlement_date=val, fixing_rate=0.046)
    assert res_sp.clean_price > 100.0
    assert res_sp.dirty_price == pytest.approx(res_sp.clean_price + res_sp.accrued_interest, abs=1e-12)

    # Z-spread round trip on FRN
    z = z_spread(frn_spread, curve, clean_price=res_sp.clean_price, settlement_date=val, fixing_rate=0.046)
    assert abs(z) < 1e-10
    res_z = price_from_curve(
        frn_spread, curve, z_spread_value=0.005, settlement_date=val, fixing_rate=0.046
    )
    z_solved = z_spread(
        frn_spread, curve, clean_price=res_z.clean_price, settlement_date=val, fixing_rate=0.046
    )
    assert z_solved == pytest.approx(0.005, abs=1e-11)

    with pytest.raises(ValueError, match="ZeroCurve"):
        price_from_yield(frn_par, 0.05, settlement_date=val)


def test_callable_bond_price_to_worst_and_ytw() -> None:
    terms = BondTermSheet(
        bond_id="CALL-5Y",
        bond_type=BondType.CALLABLE,
        face_value=100.0,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=0.07,
        frequency=2,
        day_count=DayCount.THIRTY_360_BOND,
        business_day_rule=BusinessDayConvention.UNADJUSTED,
        calendar="WEEKENDS",
        settlement_lag=0,
        call_schedule=(
            CallOption(call_date=date(2026, 1, 15), call_price=102.0),
            CallOption(call_date=date(2027, 1, 15), call_price=101.0),
            CallOption(call_date=date(2028, 1, 15), call_price=100.0),
        ),
    )
    settle = date(2024, 7, 15)

    # Low market yield (4% < 7% coupon): bond trades above call -> worst workout is first call (2026-01-15)
    low_y = price_from_yield(terms, 0.04, settlement_date=settle)
    assert low_y.workout_type == "call"
    assert low_y.workout_date == date(2026, 1, 15)
    assert low_y.is_option_adjusted is False
    assert "not option-adjusted" in low_y.to_dict()["pricing_note"].lower()
    assert low_y.cash_flows[-1].principal_amount == 102.0

    # High market yield (10% > 7% coupon): bond trades at discount -> worst workout is maturity
    high_y = price_from_yield(terms, 0.10, settlement_date=settle)
    assert high_y.workout_type == "maturity"
    assert high_y.workout_date == date(2029, 1, 15)
    assert high_y.is_option_adjusted is False

    # YTW round-trip at high price (above call -> YTC) and low price (below par -> YTM)
    ytw_low = yield_to_maturity(terms, clean_price=low_y.clean_price, settlement_date=settle)
    assert ytw_low == pytest.approx(0.04, abs=1e-10)
    priced_back = price_bond(terms, clean_price=low_y.clean_price, settlement_date=settle)
    assert priced_back.workout_date == date(2026, 1, 15)

    ytw_high = yield_to_maturity(terms, clean_price=high_y.clean_price, settlement_date=settle)
    assert ytw_high == pytest.approx(0.10, abs=1e-10)

    # Callable curve pricing & Z-spread to worst
    curve = ZeroCurve.from_zero_rates(settle, ["1Y", "2Y", "5Y"], [0.035, 0.038, 0.042])
    c_res = price_from_curve(terms, curve, settlement_date=settle)
    assert c_res.is_option_adjusted is False
    z_worst = z_spread(terms, curve, clean_price=c_res.clean_price, settlement_date=settle)
    assert z_worst == pytest.approx(0.0, abs=1e-10)

    # Analytic risk on callable uses worst-workout leg and matches finite difference
    risk = compute_risk_metrics(terms, 0.04, settlement_date=settle)
    fd = finite_difference_risk(terms, 0.04, bump_bp=0.5, settlement_date=settle)
    assert risk.modified_duration == pytest.approx(fd["modified_duration"], abs=1e-6)
    assert risk.modified_duration < 2.0  # called in 1.5 years, not 5 years


def test_callable_mid_period_call_date() -> None:
    terms = BondTermSheet(
        bond_id="CALL-MID",
        bond_type=BondType.CALLABLE,
        face_value=100.0,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=0.08,
        frequency=2,
        day_count=DayCount.THIRTY_360_BOND,
        settlement_lag=0,
        call_schedule=(CallOption(call_date=date(2025, 4, 15), call_price=101.0),),
    )
    settle = date(2024, 7, 15)
    res = price_from_yield(terms, 0.03, settlement_date=settle)
    assert res.workout_type == "call"
    assert res.workout_date == date(2025, 4, 15)
    # Final truncated period [2025-01-15, 2025-04-15] accrues 3 months = 2.0 coupon + 101.0 call
    assert res.cash_flows[-1].coupon_amount == pytest.approx(2.0, abs=1e-12)
    assert res.cash_flows[-1].principal_amount == pytest.approx(101.0, abs=1e-12)


def test_amortising_monotonicity_in_yield() -> None:
    terms = BondTermSheet(
        bond_id="AMORT-MONO",
        bond_type=BondType.AMORTISING,
        face_value=100.0,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=0.055,
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        redemption_type=RedemptionType.AMORTISING,
        amortization_schedule=(
            AmortizationStep(date=date(2025, 1, 15), amount=30.0),
            AmortizationStep(date=date(2026, 1, 15), amount=30.0),
            AmortizationStep(date=date(2027, 1, 15), amount=40.0),
        ),
    )
    settle = date(2024, 7, 15)
    yields = [-0.02, 0.0, 0.03, 0.06, 0.12]
    prices = [price_from_yield(terms, y, settlement_date=settle).clean_price for y in yields]
    assert all(p_hi > p_lo for p_hi, p_lo in zip(prices, prices[1:]))
