"""Unit and QuantLib-parity tests for bondengine.calendars."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import QuantLib as ql
import pytest

from bondengine.calendars import (
    BusinessDayConvention,
    get_calendar,
    parse_business_day_convention,
)


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def test_parse_business_day_aliases() -> None:
    assert parse_business_day_convention("Following") == BusinessDayConvention.FOLLOWING
    assert parse_business_day_convention("MF") == BusinessDayConvention.MODIFIED_FOLLOWING
    assert parse_business_day_convention("modified_following") == BusinessDayConvention.MODIFIED_FOLLOWING
    assert parse_business_day_convention("Preceding") == BusinessDayConvention.PRECEDING
    assert parse_business_day_convention("Unadjusted") == BusinessDayConvention.UNADJUSTED


def test_following_modified_following_and_preceding() -> None:
    cal = get_calendar("WEEKENDS")

    # 2024-06-30 is Sunday -> Following moves to 2024-07-01 (next month),
    # Modified Following rolls back to Friday 2024-06-28.
    sunday_eom = date(2024, 6, 30)
    assert cal.adjust(sunday_eom, BusinessDayConvention.FOLLOWING) == date(2024, 7, 1)
    assert cal.adjust(sunday_eom, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2024, 6, 28)
    assert cal.adjust(sunday_eom, BusinessDayConvention.PRECEDING) == date(2024, 6, 28)
    assert cal.adjust(sunday_eom, BusinessDayConvention.UNADJUSTED) == sunday_eom

    # Mid-month Saturday 2024-06-15 -> Modified Following moves to Monday 2024-06-17.
    mid_sat = date(2024, 6, 15)
    assert cal.adjust(mid_sat, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2024, 6, 17)
    assert cal.adjust(mid_sat, BusinessDayConvention.PRECEDING) == date(2024, 6, 14)


def test_advance_business_days_across_weekends_and_holidays() -> None:
    # TARGET: Good Friday 2024-03-29 and Easter Monday 2024-04-01 are holidays.
    cal = get_calendar("TARGET")
    thu = date(2024, 3, 28)
    assert cal.advance(thu, 0) == thu
    assert cal.advance(thu, 1) == date(2024, 4, 2)  # T+1 skips Fri, Sat, Sun, Mon
    assert cal.advance(thu, 2) == date(2024, 4, 3)
    assert cal.advance(date(2024, 4, 2), -1) == thu


def test_custom_holidays_and_india_calendar() -> None:
    in_cal = get_calendar("INDIA", extra_holidays=[date(2024, 11, 1)])
    assert in_cal.is_holiday(date(2024, 1, 26))  # Republic Day
    assert in_cal.is_holiday(date(2024, 8, 15))  # Independence Day
    assert in_cal.is_holiday(date(2024, 11, 1))  # Custom Diwali holiday
    assert in_cal.is_business_day(date(2024, 11, 4))


def test_is_end_of_month() -> None:
    cal = get_calendar("TARGET")
    # June 29-30 2024 are weekend, so Friday June 28 is last business day of month.
    assert cal.is_end_of_month(date(2024, 6, 28)) is True
    assert cal.is_end_of_month(date(2024, 6, 27)) is False
    assert cal.is_end_of_month(date(2024, 2, 29)) is True


def test_quantlib_parity_target_and_us_govt_2020_to_2030() -> None:
    our_target = get_calendar("TARGET")
    ql_target = ql.TARGET()

    our_us = get_calendar("US_GOVT")
    ql_us = ql.UnitedStates(ql.UnitedStates.GovernmentBond)

    cur = date(2020, 1, 1)
    end = date(2030, 12, 31)
    while cur <= end:
        qd = _to_ql_date(cur)
        assert our_target.is_business_day(cur) == ql_target.isBusinessDay(qd), f"TARGET mismatch on {cur}"
        assert our_us.is_business_day(cur) == ql_us.isBusinessDay(qd), f"US_GOVT mismatch on {cur}"
        cur += timedelta(days=1)


def test_invalid_calendar_inputs() -> None:
    cal = get_calendar("WEEKENDS")
    with pytest.raises(ValueError, match="Unknown holiday calendar"):
        get_calendar("MARS")
    with pytest.raises(ValueError, match="Unsupported business day rule"):
        parse_business_day_convention("NextWeek")
    with pytest.raises(ValueError, match="datetime.date"):
        cal.is_holiday(datetime(2024, 5, 1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="business_days"):
        cal.advance(date(2024, 5, 1), True)  # type: ignore[arg-type]
