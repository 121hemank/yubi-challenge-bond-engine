"""Coupon schedule generation with backward generation, stubs, and EOM rules."""

from __future__ import annotations

import calendar as py_calendar
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from functools import lru_cache

from bondengine.calendars import (
    BusinessDayConvention,
    Calendar,
    get_calendar,
    parse_business_day_convention,
)

_VALID_FREQUENCIES = frozenset({0, 1, 2, 4, 12})


class StubType(str, Enum):
    """Stub placement and length conventions for coupon schedules."""

    SHORT_FRONT = "short_front"
    LONG_FRONT = "long_front"
    SHORT_BACK = "short_back"
    LONG_BACK = "long_back"
    NONE = "none"


_STUB_ALIASES: dict[str, StubType] = {
    "short_front": StubType.SHORT_FRONT,
    "short front": StubType.SHORT_FRONT,
    "short_initial": StubType.SHORT_FRONT,
    "short initial": StubType.SHORT_FRONT,
    "long_front": StubType.LONG_FRONT,
    "long front": StubType.LONG_FRONT,
    "long_initial": StubType.LONG_FRONT,
    "long initial": StubType.LONG_FRONT,
    "short_back": StubType.SHORT_BACK,
    "short back": StubType.SHORT_BACK,
    "short_final": StubType.SHORT_BACK,
    "short final": StubType.SHORT_BACK,
    "long_back": StubType.LONG_BACK,
    "long back": StubType.LONG_BACK,
    "long_final": StubType.LONG_BACK,
    "long final": StubType.LONG_BACK,
    "none": StubType.NONE,
    "no_stub": StubType.NONE,
}


def parse_stub_type(value: StubType | str) -> StubType:
    """Parse a StubType enum or string alias."""
    if isinstance(value, StubType):
        return value
    if not isinstance(value, str):
        raise ValueError(f"stub_type must be a string, got {type(value).__name__}")
    key = " ".join(value.strip().lower().replace("-", "_").split())
    if key not in _STUB_ALIASES:
        supported = ", ".join(s.value for s in StubType)
        raise ValueError(f"Unsupported stub_type '{value}'. Supported: {supported}")
    return _STUB_ALIASES[key]


@dataclass(frozen=True)
class CouponPeriod:
    """A single accrual/payment period in a bond schedule."""

    index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    is_stub: bool


@dataclass(frozen=True)
class Schedule:
    """Immutable coupon schedule for a bond."""

    periods: tuple[CouponPeriod, ...]
    frequency: int
    end_of_month: bool

    def __len__(self) -> int:
        return len(self.periods)

    @property
    def accrual_dates(self) -> tuple[date, ...]:
        """Return unique ordered boundary dates [start, c1, ..., maturity]."""
        if not self.periods:
            return ()
        return (self.periods[0].accrual_start,) + tuple(
            p.accrual_end for p in self.periods
        )

    @property
    def payment_dates(self) -> tuple[date, ...]:
        """Return business-day adjusted payment dates for each period."""
        return tuple(p.payment_date for p in self.periods)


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


def _backward_dates(
    start: date, end: date, period_months: int, eom: bool, long_stub: bool, allow_stub: bool
) -> tuple[list[date], bool]:
    """Generate unadjusted dates backward from `end` toward `start`."""
    inner: list[date] = []
    k = 1
    while True:
        candidate = _step_months(end, -k * period_months, eom)
        if candidate <= start:
            exact = candidate == start
            break
        inner.append(candidate)
        k += 1

    if not exact and not allow_stub:
        raise ValueError(
            f"Dates {start.isoformat()} to {end.isoformat()} do not align on {period_months}-month grid without a stub"
        )

    if not exact and long_stub and inner:
        inner.pop()  # Merge front stub with the first regular period.

    return [start, *reversed(inner), end], not exact


def _forward_dates(
    start: date, end: date, period_months: int, eom: bool, long_stub: bool
) -> tuple[list[date], bool]:
    """Generate unadjusted dates forward from `start` toward `end`."""
    inner: list[date] = []
    k = 1
    while True:
        candidate = _step_months(start, k * period_months, eom)
        if candidate >= end:
            exact = candidate == end
            break
        inner.append(candidate)
        k += 1

    if not exact and long_stub and inner:
        inner.pop()  # Merge back stub with the last regular period.

    return [start, *inner, end], not exact


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    *,
    calendar: Calendar | str = "WEEKENDS",
    business_day_rule: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    stub_type: StubType | str = StubType.SHORT_FRONT,
    end_of_month: bool = False,
    accrual_adjusted: bool = False,
    first_coupon_date: date | None = None,
    penultimate_coupon_date: date | None = None,
) -> Schedule:
    """Generate a deterministic coupon schedule for a bond.

    By default, dates step backward from `maturity_date` so any unaligned stub
    sits at the front (`short_front`). Set `stub_type` to `long_front`,
    `short_back`, `long_back`, or `none`, or pass explicit
    `first_coupon_date` / `penultimate_coupon_date`.

    Accrual dates remain unadjusted by default (standard for fixed-rate bonds
    and Actual/Actual ICMA), while `payment_date` is adjusted using `calendar`
    and `business_day_rule`. Set `accrual_adjusted=True` to adjust accrual
    boundaries as well.
    """
    issue = _require_date(issue_date, "issue_date")
    maturity = _require_date(maturity_date, "maturity_date")
    if maturity <= issue:
        raise ValueError(
            f"maturity_date ({maturity.isoformat()}) must be strictly after issue_date ({issue.isoformat()})"
        )
    if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency not in _VALID_FREQUENCIES:
        raise ValueError(
            f"frequency must be one of {sorted(_VALID_FREQUENCIES)}, got {frequency!r}"
        )

    cal = get_calendar(calendar)
    bdc = parse_business_day_convention(business_day_rule)
    stub = parse_stub_type(stub_type)

    first_cpn = (
        _require_date(first_coupon_date, "first_coupon_date")
        if first_coupon_date is not None
        else None
    )
    penult_cpn = (
        _require_date(penultimate_coupon_date, "penultimate_coupon_date")
        if penultimate_coupon_date is not None
        else None
    )

    return _generate_schedule_cached(
        issue,
        maturity,
        frequency,
        cal,
        bdc,
        stub,
        end_of_month,
        accrual_adjusted,
        first_cpn,
        penult_cpn,
    )


@lru_cache(maxsize=4096)
def _generate_schedule_cached(
    issue: date,
    maturity: date,
    frequency: int,
    cal: Calendar,
    bdc: BusinessDayConvention,
    stub: StubType,
    end_of_month: bool,
    accrual_adjusted: bool,
    first_cpn: date | None,
    penult_cpn: date | None,
) -> Schedule:
    if frequency == 0:
        if first_cpn is not None or penult_cpn is not None:
            raise ValueError(
                "Zero-coupon bonds (frequency=0) cannot specify first_coupon_date or penultimate_coupon_date"
            )
        acc_start = cal.adjust(issue, bdc) if accrual_adjusted else issue
        acc_end = cal.adjust(maturity, bdc) if accrual_adjusted else maturity
        pay_date = cal.adjust(maturity, bdc)
        period = CouponPeriod(
            index=1,
            accrual_start=acc_start,
            accrual_end=acc_end,
            payment_date=pay_date,
            ref_start=acc_start,
            ref_end=acc_end,
            is_stub=False,
        )
        return Schedule(periods=(period,), frequency=0, end_of_month=False)

    period_months = 12 // frequency

    if first_cpn is not None and not (issue < first_cpn <= maturity):
        raise ValueError(
            "first_coupon_date must satisfy issue_date < first_coupon_date <= maturity_date"
        )
    if penult_cpn is not None and not (issue <= penult_cpn < maturity):
        raise ValueError(
            "penultimate_coupon_date must satisfy issue_date <= penultimate_coupon_date < maturity_date"
        )
    if first_cpn is not None and penult_cpn is not None and first_cpn > penult_cpn:
        raise ValueError("first_coupon_date must be on or before penultimate_coupon_date")

    has_front_stub = False
    has_back_stub = False

    if first_cpn is not None or penult_cpn is not None:
        grid_start = first_cpn or issue
        grid_end = penult_cpn or maturity
        eom_active = end_of_month and cal.is_end_of_month(grid_end)

        if grid_start == grid_end:
            core_dates = [grid_start]
        else:
            core_dates, core_has_stub = _backward_dates(
                grid_start,
                grid_end,
                period_months,
                eom_active,
                long_stub=False,
                allow_stub=True,
            )
            if core_has_stub and first_cpn is not None:
                raise ValueError(
                    "first_coupon_date does not align with regular periods ending at maturity/penultimate_coupon_date"
                )
            has_front_stub = core_has_stub

        raw_dates = list(core_dates)
        if first_cpn is not None and first_cpn > issue:
            raw_dates = [issue, *raw_dates]
            has_front_stub = _step_months(first_cpn, -period_months, eom_active) != issue
        if penult_cpn is not None and penult_cpn < maturity:
            raw_dates = [*raw_dates, maturity]
            has_back_stub = _step_months(penult_cpn, period_months, eom_active) != maturity

    elif stub in (StubType.SHORT_BACK, StubType.LONG_BACK):
        eom_active = end_of_month and cal.is_end_of_month(issue)
        raw_dates, has_back_stub = _forward_dates(
            issue,
            maturity,
            period_months,
            eom_active,
            long_stub=(stub == StubType.LONG_BACK),
        )
    else:
        eom_active = end_of_month and cal.is_end_of_month(maturity)
        raw_dates, has_front_stub = _backward_dates(
            issue,
            maturity,
            period_months,
            eom_active,
            long_stub=(stub == StubType.LONG_FRONT),
            allow_stub=(stub != StubType.NONE),
        )

    periods: list[CouponPeriod] = []
    n_periods = len(raw_dates) - 1
    for idx in range(n_periods):
        raw_start = raw_dates[idx]
        raw_end = raw_dates[idx + 1]

        is_front = idx == 0 and has_front_stub
        is_back = idx == n_periods - 1 and has_back_stub
        is_stub = is_front or is_back

        if is_front and not is_back:
            ref_end = raw_end
            ref_start = _step_months(raw_end, -period_months, eom_active)
        elif is_back and not is_front:
            ref_start = raw_start
            ref_end = _step_months(raw_start, period_months, eom_active)
        elif is_front and is_back:
            # Single-period bond with both explicit front and back stubs.
            ref_end = raw_end
            ref_start = _step_months(raw_end, -period_months, eom_active)
        else:
            ref_start = raw_start
            ref_end = raw_end

        acc_start = cal.adjust(raw_start, bdc) if accrual_adjusted else raw_start
        acc_end = cal.adjust(raw_end, bdc) if accrual_adjusted else raw_end
        if accrual_adjusted:
            ref_start_out = cal.adjust(ref_start, bdc)
            ref_end_out = cal.adjust(ref_end, bdc)
        else:
            ref_start_out = ref_start
            ref_end_out = ref_end

        if acc_end == acc_start:
            # Adjusted boundaries collapsed a zero-length stub (e.g., holiday issue rolling onto first coupon).
            continue
        if acc_end < acc_start:
            raise ValueError(
                f"Adjusted accrual period {idx + 1} inverted ({acc_start} -> {acc_end})"
            )

        pay_date = cal.adjust(raw_end, bdc)
        periods.append(
            CouponPeriod(
                index=len(periods) + 1,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                ref_start=ref_start_out,
                ref_end=ref_end_out,
                is_stub=is_stub,
            )
        )

    if not periods:
        raise ValueError(
            f"Adjusted schedule between {issue.isoformat()} and {maturity.isoformat()} has no remaining periods"
        )

    return Schedule(periods=tuple(periods), frequency=frequency, end_of_month=end_of_month)
