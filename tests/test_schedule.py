"""Unit, property, and QuantLib-parity tests for bondengine.schedule."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import QuantLib as ql
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention, get_calendar
from bondengine.daycount import DayCount, year_fraction
from bondengine.schedule import StubType, generate_schedule, parse_stub_type


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _from_ql_date(qd: ql.Date) -> date:
    return date(qd.year(), qd.month(), qd.dayOfMonth())


def _ql_bdc(bdc: BusinessDayConvention) -> int:
    return {
        BusinessDayConvention.FOLLOWING: ql.Following,
        BusinessDayConvention.MODIFIED_FOLLOWING: ql.ModifiedFollowing,
        BusinessDayConvention.PRECEDING: ql.Preceding,
        BusinessDayConvention.UNADJUSTED: ql.Unadjusted,
    }[bdc]


def _ql_period(freq: int) -> ql.Period:
    return {
        1: ql.Period(ql.Annual),
        2: ql.Period(ql.Semiannual),
        4: ql.Period(ql.Quarterly),
        12: ql.Period(ql.Monthly),
    }[freq]


def test_regular_semiannual_schedule_and_holiday_roll() -> None:
    # 2024-06-30 is Sunday -> payment date rolls back to 2024-06-28 under Modified Following.
    sched = generate_schedule(
        issue_date=date(2023, 12, 31),
        maturity_date=date(2025, 6, 30),
        frequency=2,
        calendar="TARGET",
        business_day_rule=BusinessDayConvention.MODIFIED_FOLLOWING,
        end_of_month=True,
    )
    assert len(sched) == 3
    assert sched.accrual_dates == (
        date(2023, 12, 31),
        date(2024, 6, 30),
        date(2024, 12, 31),
        date(2025, 6, 30),
    )
    assert sched.payment_dates == (
        date(2024, 6, 28),
        date(2024, 12, 31),
        date(2025, 6, 30),
    )
    assert all(not p.is_stub for p in sched.periods)


def test_short_and_long_front_stubs() -> None:
    short = generate_schedule(
        issue_date=date(2024, 3, 15),
        maturity_date=date(2026, 1, 15),
        frequency=2,
        stub_type=StubType.SHORT_FRONT,
    )
    assert short.accrual_dates == (
        date(2024, 3, 15),
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
    )
    assert short.periods[0].is_stub is True
    assert short.periods[0].ref_start == date(2024, 1, 15)
    assert short.periods[0].ref_end == date(2024, 7, 15)
    assert all(not p.is_stub for p in short.periods[1:])

    long_front = generate_schedule(
        issue_date=date(2024, 3, 15),
        maturity_date=date(2026, 1, 15),
        frequency=2,
        stub_type=StubType.LONG_FRONT,
    )
    assert long_front.accrual_dates == (
        date(2024, 3, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
    )
    assert long_front.periods[0].is_stub is True
    # ICMA year fraction on the long front stub [2024-03-15, 2025-01-15]
    p0 = long_front.periods[0]
    yf = year_fraction(
        p0.accrual_start,
        p0.accrual_end,
        DayCount.ACT_ACT_ICMA,
        ref_start=p0.ref_start,
        ref_end=p0.ref_end,
        frequency=2,
    )
    assert 0.5 < yf < 1.0


def test_short_and_long_back_stubs() -> None:
    short_back = generate_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 10, 15),
        frequency=2,
        stub_type=StubType.SHORT_BACK,
    )
    assert short_back.accrual_dates == (
        date(2024, 1, 15),
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2025, 10, 15),
    )
    assert short_back.periods[-1].is_stub is True
    assert short_back.periods[-1].ref_start == date(2025, 7, 15)
    assert short_back.periods[-1].ref_end == date(2026, 1, 15)

    long_back = generate_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 10, 15),
        frequency=2,
        stub_type=StubType.LONG_BACK,
    )
    assert long_back.accrual_dates == (
        date(2024, 1, 15),
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 10, 15),
    )
    assert long_back.periods[-1].is_stub is True


def test_explicit_first_and_penultimate_coupon_dates() -> None:
    sched = generate_schedule(
        issue_date=date(2024, 3, 15),
        maturity_date=date(2026, 4, 15),
        frequency=2,
        first_coupon_date=date(2025, 1, 15),
        penultimate_coupon_date=date(2026, 1, 15),
    )
    assert sched.accrual_dates == (
        date(2024, 3, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2026, 1, 15),
        date(2026, 4, 15),
    )
    assert sched.periods[0].is_stub is True
    assert sched.periods[1].is_stub is False
    assert sched.periods[2].is_stub is False
    assert sched.periods[3].is_stub is True


def test_eom_leap_day_and_zero_coupon() -> None:
    eom_leap = generate_schedule(
        issue_date=date(2024, 1, 31),
        maturity_date=date(2025, 2, 28),
        frequency=2,
        calendar="WEEKENDS",
        business_day_rule=BusinessDayConvention.UNADJUSTED,
        end_of_month=True,
    )
    assert eom_leap.accrual_dates == (
        date(2024, 1, 31),
        date(2024, 2, 29),
        date(2024, 8, 31),
        date(2025, 2, 28),
    )

    zero = generate_schedule(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 6, 28),  # Sunday -> rolls to Monday 2026-06-29 under Following
        frequency=0,
        calendar="WEEKENDS",
        business_day_rule=BusinessDayConvention.FOLLOWING,
    )
    assert len(zero) == 1
    assert zero.periods[0].accrual_start == date(2024, 1, 15)
    assert zero.periods[0].accrual_end == date(2026, 6, 28)
    assert zero.periods[0].payment_date == date(2026, 6, 29)


def test_invalid_schedule_inputs() -> None:
    with pytest.raises(ValueError, match="strictly after"):
        generate_schedule(date(2025, 1, 1), date(2025, 1, 1), 2)
    with pytest.raises(ValueError, match="frequency"):
        generate_schedule(date(2024, 1, 1), date(2025, 1, 1), 3)
    with pytest.raises(ValueError, match="without a stub"):
        generate_schedule(
            date(2024, 3, 15), date(2026, 1, 15), 2, stub_type=StubType.NONE
        )
    with pytest.raises(ValueError, match="Unsupported stub_type"):
        parse_stub_type("middle")
    with pytest.raises(ValueError, match="datetime.date"):
        generate_schedule(datetime(2024, 1, 1), date(2025, 1, 1), 2)  # type: ignore[arg-type]


@given(
    issue=st.dates(min_value=date(2015, 1, 1), max_value=date(2030, 12, 31)),
    span_days=st.integers(min_value=60, max_value=3650),
    freq=st.sampled_from([1, 2, 4, 12]),
    bdc=st.sampled_from(
        [
            BusinessDayConvention.FOLLOWING,
            BusinessDayConvention.MODIFIED_FOLLOWING,
            BusinessDayConvention.PRECEDING,
        ]
    ),
    eom=st.booleans(),
)
@settings(max_examples=150)
def test_schedule_invariants_and_quantlib_parity(
    issue: date,
    span_days: int,
    freq: int,
    bdc: BusinessDayConvention,
    eom: bool,
) -> None:
    maturity = issue + timedelta(days=span_days)
    cal = get_calendar("TARGET")
    sched = generate_schedule(
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        calendar=cal,
        business_day_rule=bdc,
        stub_type=StubType.SHORT_FRONT,
        end_of_month=eom,
        accrual_adjusted=True,
    )

    assert len(sched) >= 1
    for i, period in enumerate(sched.periods):
        assert period.index == i + 1
        assert period.accrual_start < period.accrual_end
        assert cal.is_business_day(period.payment_date)
        if i > 0:
            assert sched.periods[i - 1].accrual_end == period.accrual_start

    ql_bdc = _ql_bdc(bdc)
    ql_sched = ql.Schedule(
        _to_ql_date(issue),
        _to_ql_date(maturity),
        _ql_period(freq),
        ql.TARGET(),
        ql_bdc,
        ql_bdc,
        ql.DateGeneration.Backward,
        eom,
    )
    ql_dates = tuple(_from_ql_date(d) for d in ql_sched)
    assert sched.accrual_dates == ql_dates
