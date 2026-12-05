"""Tests for fixed and zero-coupon pricing, accrued interest, YTM, and QuantLib parity."""

from __future__ import annotations

from datetime import date, timedelta

import QuantLib as ql
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCount
from bondengine.pricing import (
    SolverConvergenceError,
    accrued_interest,
    build_cash_flows,
    price_bond,
    price_from_yield,
    price_yield_batch_vectorized,
    resolve_settlement_date,
    yield_to_maturity,
)
from bondengine.schedule import StubType
from bondengine.termsheet import BondTermSheet, BondType


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _ql_day_counter(dc: DayCount) -> ql.DayCounter:
    return {
        DayCount.THIRTY_360_BOND: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.EurobondBasis),
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_365_FIXED: ql.Actual365Fixed(),
        DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
    }[dc]


def _ql_calendar(name: str) -> ql.Calendar:
    return {
        "NONE": ql.NullCalendar(),
        "WEEKENDS": ql.WeekendsOnly(),
        "TARGET": ql.TARGET(),
        "US_GOVT": ql.UnitedStates(ql.UnitedStates.GovernmentBond),
    }[name]


def _ql_bdc(bdc: BusinessDayConvention) -> int:
    return {
        BusinessDayConvention.FOLLOWING: ql.Following,
        BusinessDayConvention.MODIFIED_FOLLOWING: ql.ModifiedFollowing,
        BusinessDayConvention.PRECEDING: ql.Preceding,
        BusinessDayConvention.UNADJUSTED: ql.Unadjusted,
    }[bdc]


def _ql_frequency(freq: int) -> int:
    return {
        1: ql.Annual,
        2: ql.Semiannual,
        4: ql.Quarterly,
        12: ql.Monthly,
    }[freq]


def test_par_bond_on_coupon_date_and_dirty_equals_clean_plus_accrued() -> None:
    for dc in (
        DayCount.THIRTY_360_BOND,
        DayCount.THIRTY_E_360,
        DayCount.ACT_ACT_ICMA,
    ):
        terms = BondTermSheet(
            bond_id="PAR-TEST",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            face_value=100.0,
            coupon_rate=0.05,
            frequency=2,
            day_count=dc,
            business_day_rule=BusinessDayConvention.UNADJUSTED,
            calendar="WEEKENDS",
        )
        # Settlement on coupon date 2024-07-15 with coupon == yield == 5% -> exact par.
        res = price_from_yield(terms, 0.05, settlement_date=date(2024, 7, 15))
        assert res.accrued_interest == 0.0
        assert res.clean_price == pytest.approx(100.0, abs=1e-12)
        assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)
        assert len(res.cash_flows) == 9  # 2024-07-15 coupon already paid

        # Mid-period settlement: dirty == clean + accrued
        mid = price_from_yield(terms, 0.05, settlement_date=date(2024, 9, 15))
        assert mid.accrued_interest > 0.0
        assert mid.dirty_price == pytest.approx(mid.clean_price + mid.accrued_interest, abs=1e-12)


def test_price_falls_as_yield_rises_and_round_trip() -> None:
    terms = BondTermSheet(
        bond_id="MONO-TEST",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        face_value=1000.0,
        coupon_rate=0.045,
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        calendar="TARGET",
    )
    settle = date(2024, 10, 15)
    yields = [-0.03, -0.005, 0.0, 0.025, 0.045, 0.08, 0.25]
    prices = [price_from_yield(terms, y, settlement_date=settle).clean_price for y in yields]
    assert all(p_hi > p_lo for p_hi, p_lo in zip(prices, prices[1:]))

    for y, clean in zip(yields, prices):
        solved_y = yield_to_maturity(terms, clean_price=clean, settlement_date=settle)
        assert solved_y == pytest.approx(y, abs=1e-10)
        re_priced = price_from_yield(terms, solved_y, settlement_date=settle)
        assert re_priced.clean_price == pytest.approx(clean, abs=1e-10)


def test_zero_coupon_bond_and_negative_yield() -> None:
    zcb = BondTermSheet(
        bond_id="ZCB-5Y",
        bond_type=BondType.ZERO,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        face_value=100.0,
        coupon_rate=0.0,
        frequency=0,
        day_count=DayCount.ACT_365_FIXED,
        calendar="TARGET",
        compounding_frequency=1,
    )
    settle = date(2024, 7, 15)
    # Negative yield gives clean == dirty > face_value, zero accrued.
    res = price_from_yield(zcb, -0.015, settlement_date=settle)
    assert res.accrued_interest == 0.0
    assert res.dirty_price == pytest.approx(res.clean_price, abs=1e-14)
    assert res.clean_price > 100.0

    y_back = yield_to_maturity(zcb, clean_price=res.clean_price, settlement_date=settle)
    assert y_back == pytest.approx(-0.015, abs=1e-11)

    # Compare against QuantLib ZeroCouponBond
    ql_zcb = ql.ZeroCouponBond(
        2, ql.TARGET(), 100.0, _to_ql_date(zcb.maturity_date), ql.ModifiedFollowing, 100.0, _to_ql_date(zcb.issue_date)
    )
    ql_dc = _ql_day_counter(DayCount.ACT_365_FIXED)
    ql_clean = ql_zcb.cleanPrice(-0.015, ql_dc, ql.Compounded, ql.Annual, _to_ql_date(settle))
    assert res.clean_price == pytest.approx(ql_clean, abs=1e-10)


def test_settlement_lag_and_leap_day_eom_and_stubs() -> None:
    terms = BondTermSheet(
        bond_id="STUB-EOM-LEAP",
        issue_date=date(2024, 2, 29),
        maturity_date=date(2026, 8, 31),
        face_value=100.0,
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        calendar="TARGET",
        settlement_lag=2,
        stub_type=StubType.SHORT_FRONT,
        end_of_month=True,
    )
    # Valuation on Thursday 2024-03-28 (Good Friday 03-29 and Easter Monday 04-01 are TARGET holidays) -> T+2 = 2024-04-03
    settle = resolve_settlement_date(terms, valuation_date=date(2024, 3, 28))
    assert settle == date(2024, 4, 3)

    res = price_bond(terms, ytm=0.055, valuation_date=date(2024, 3, 28))
    assert res.settlement_date == date(2024, 4, 3)
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)

    # Principal sum equals face_value
    all_cfs = build_cash_flows(terms)
    assert sum(cf.principal_amount for cf in all_cfs) == pytest.approx(100.0, abs=1e-12)


def test_invalid_settlement_and_solver_non_convergence() -> None:
    terms = BondTermSheet(
        bond_id="ERR-BOND",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 1, 15),
        face_value=100.0,
        coupon_rate=0.05,
        frequency=2,
        day_count=DayCount.THIRTY_360_BOND,
    )
    with pytest.raises(ValueError, match="before issue_date"):
        resolve_settlement_date(terms, settlement_date=date(2024, 1, 14))
    with pytest.raises(ValueError, match="strictly before maturity_date"):
        resolve_settlement_date(terms, settlement_date=date(2026, 1, 15))
    with pytest.raises(SolverConvergenceError, match="strictly positive"):
        yield_to_maturity(terms, dirty_price=0.0, settlement_date=date(2024, 6, 15))
    with pytest.raises(SolverConvergenceError, match="strictly positive"):
        yield_to_maturity(terms, clean_price=-5.0, settlement_date=date(2024, 6, 15))
    # Even when accrued > |clean_price| (so dirty > 0), clean_price <= 0 must be rejected.
    with pytest.raises(ValueError, match="clean_price must be strictly positive"):
        yield_to_maturity(terms, clean_price=0.0, settlement_date=date(2024, 6, 15))
    with pytest.raises(ValueError, match="clean_price must be strictly positive"):
        yield_to_maturity(terms, clean_price=-0.5, settlement_date=date(2024, 6, 15))
    with pytest.raises(ValueError, match="clean_price must be strictly positive"):
        price_bond(terms, clean_price=0.0, settlement_date=date(2024, 6, 15))
    with pytest.raises(SolverConvergenceError, match="finite number"):
        yield_to_maturity(terms, clean_price=float("nan"), settlement_date=date(2024, 6, 15))
    with pytest.raises(SolverConvergenceError, match="did not converge"):
        yield_to_maturity(terms, clean_price=92.5, settlement_date=date(2024, 6, 15), max_iter=1)


@given(
    issue_year=st.integers(min_value=2020, max_value=2026),
    issue_month=st.integers(min_value=1, max_value=12),
    issue_day=st.integers(min_value=1, max_value=28),
    years=st.integers(min_value=1, max_value=10),
    stub_shift=st.integers(min_value=0, max_value=90),
    freq=st.sampled_from([1, 2, 4]),
    dc=st.sampled_from(
        [
            DayCount.THIRTY_360_BOND,
            DayCount.THIRTY_E_360,
            DayCount.ACT_360,
            DayCount.ACT_365_FIXED,
            DayCount.ACT_ACT_ICMA,
        ]
    ),
    cal_name=st.sampled_from(["WEEKENDS", "TARGET", "US_GOVT"]),
    bdc=st.sampled_from(
        [
            BusinessDayConvention.FOLLOWING,
            BusinessDayConvention.MODIFIED_FOLLOWING,
            BusinessDayConvention.PRECEDING,
        ]
    ),
    coupon=st.floats(min_value=0.01, max_value=0.12, allow_nan=False, allow_infinity=False),
    ytm=st.floats(min_value=-0.03, max_value=0.15, allow_nan=False, allow_infinity=False),
    settle_frac=st.floats(min_value=0.0, max_value=0.85, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=120)
def test_quantlib_parity_fixed_bonds(
    issue_year: int,
    issue_month: int,
    issue_day: int,
    years: int,
    stub_shift: int,
    freq: int,
    dc: DayCount,
    cal_name: str,
    bdc: BusinessDayConvention,
    coupon: float,
    ytm: float,
    settle_frac: float,
) -> None:
    issue = date(issue_year, issue_month, issue_day) + timedelta(days=stub_shift)
    maturity = date(issue_year + years, issue_month, issue_day)
    if maturity <= issue + timedelta(days=30):
        maturity = issue + timedelta(days=365)

    terms = BondTermSheet(
        bond_id="PARITY",
        issue_date=issue,
        maturity_date=maturity,
        face_value=100.0,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        business_day_rule=bdc,
        calendar=cal_name,
        stub_type=StubType.SHORT_FRONT,
    )

    total_days = (maturity - issue).days
    settle = issue + timedelta(days=int(total_days * settle_frac))
    # Avoid the narrow window where payment_date rolled across unadjusted accrual_end
    all_cfs = build_cash_flows(terms)
    if any(
        min(cf.accrual_end, cf.payment_date) <= settle <= max(cf.accrual_end, cf.payment_date)
        and cf.accrual_end != cf.payment_date
        for cf in all_cfs
    ):
        settle = issue

    res = price_from_yield(terms, ytm, settlement_date=settle)

    ql_cal = _ql_calendar(cal_name)
    ql_dc = _ql_day_counter(dc)
    ql_sched = ql.Schedule(
        _to_ql_date(issue),
        _to_ql_date(maturity),
        ql.Period(_ql_frequency(freq)),
        ql_cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(
        terms.settlement_lag,
        100.0,
        ql_sched,
        [coupon],
        ql_dc,
        _ql_bdc(bdc),
    )
    ql_settle = _to_ql_date(settle)
    ql_freq = _ql_frequency(freq)

    ql_accrued = ql_bond.accruedAmount(ql_settle)
    ql_dirty = ql_bond.dirtyPrice(ytm, ql_dc, ql.Compounded, ql_freq, ql_settle)
    ql_clean = ql_bond.cleanPrice(ytm, ql_dc, ql.Compounded, ql_freq, ql_settle)

    assert res.accrued_interest == pytest.approx(ql_accrued, abs=1e-9)
    assert res.dirty_price == pytest.approx(ql_dirty, abs=1e-9)
    assert res.clean_price == pytest.approx(ql_clean, abs=1e-9)

    # Round-trip YTM parity (note QuantLib clean price -> yield)
    solved_y = yield_to_maturity(terms, clean_price=res.clean_price, settlement_date=settle)
    assert solved_y == pytest.approx(ytm, abs=1e-9)

    ql_y = ql_bond.bondYield(
        ql.BondPrice(ql_clean, ql.BondPrice.Clean),
        ql_dc,
        ql.Compounded,
        ql_freq,
        ql_settle,
        1e-12,
    )
    assert solved_y == pytest.approx(ql_y, abs=1e-8)


def test_vectorized_batch_matches_single_bond_pricing() -> None:
    settle = date(2025, 1, 15)
    terms_list = [
        BondTermSheet(
            bond_id="VEC-1",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            face_value=100.0,
            coupon_rate=0.055,
            frequency=2,
            day_count=DayCount.ACT_ACT_ICMA,
        ),
        BondTermSheet(
            bond_id="VEC-2",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            face_value=1000.0,
            coupon_rate=0.042,
            frequency=2,
            day_count=DayCount.ACT_ACT_ICMA,
        ),
        BondTermSheet(
            bond_id="VEC-3",
            issue_date=date(2023, 7, 15),
            maturity_date=date(2033, 7, 15),
            face_value=100.0,
            coupon_rate=0.06,
            frequency=4,
            day_count=DayCount.THIRTY_360_BOND,
        ),
        BondTermSheet(
            bond_id="VEC-ZERO",
            bond_type=BondType.ZERO,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            face_value=100.0,
            coupon_rate=0.0,
            frequency=0,
            day_count=DayCount.ACT_365_FIXED,
        ),
    ]
    ytms = [0.048, -0.01, 0.065, 0.045]

    c_vec, d_vec, a_vec = price_yield_batch_vectorized(
        terms_list, ytms, settlement_date=settle
    )
    for i, (terms, y) in enumerate(zip(terms_list, ytms)):
        single = price_from_yield(terms, y, settlement_date=settle)
        assert c_vec[i] == pytest.approx(single.clean_price, abs=1e-12)
        assert d_vec[i] == pytest.approx(single.dirty_price, abs=1e-12)
        assert a_vec[i] == pytest.approx(single.accrued_interest, abs=1e-12)
