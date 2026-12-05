"""Business-day calendars, date adjustment rules, and business-day shifting.

All built-in calendars are self-contained and deterministic (no network calls).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from functools import lru_cache
from typing import Callable, Iterable


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment rules."""

    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"
    UNADJUSTED = "Unadjusted"


_BDC_ALIASES: dict[str, BusinessDayConvention] = {
    "following": BusinessDayConvention.FOLLOWING,
    "f": BusinessDayConvention.FOLLOWING,
    "modified following": BusinessDayConvention.MODIFIED_FOLLOWING,
    "modifiedfollowing": BusinessDayConvention.MODIFIED_FOLLOWING,
    "mod following": BusinessDayConvention.MODIFIED_FOLLOWING,
    "mf": BusinessDayConvention.MODIFIED_FOLLOWING,
    "preceding": BusinessDayConvention.PRECEDING,
    "p": BusinessDayConvention.PRECEDING,
    "unadjusted": BusinessDayConvention.UNADJUSTED,
    "u": BusinessDayConvention.UNADJUSTED,
}


def parse_business_day_convention(
    value: BusinessDayConvention | str,
) -> BusinessDayConvention:
    """Parse a BusinessDayConvention enum or string alias."""
    if isinstance(value, BusinessDayConvention):
        return value
    if not isinstance(value, str):
        raise ValueError(
            f"Business day convention must be a string, got {type(value).__name__}"
        )
    key = " ".join(value.strip().lower().replace("_", " ").split())
    if key not in _BDC_ALIASES:
        supported = ", ".join(c.value for c in BusinessDayConvention)
        raise ValueError(
            f"Unsupported business day rule '{value}'. Supported: {supported}"
        )
    return _BDC_ALIASES[key]


def _require_date(value: object, name: str = "date") -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{name} must be a datetime.date, got {type(value).__name__}")
    return value


def _easter_sunday(year: int) -> date:
    """Compute Gregorian Easter Sunday using the anonymous Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day_offset = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day_offset + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th (1-based) occurrence of weekday (0=Mon..6=Sun) in a month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (0=Mon..6=Sun) in a month."""
    next_month = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last_day = next_month - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def _observed_us(d: date) -> date:
    """US Federal holiday observance: Sat -> Fri, Sun -> Mon."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _observed_sun_only(d: date) -> date:
    """Shift Sunday to Monday; leave Saturday unshifted (no Friday observance)."""
    return d + timedelta(days=1) if d.weekday() == 6 else d


@lru_cache(maxsize=256)
def _target_holidays_for_year(year: int) -> frozenset[date]:
    easter = _easter_sunday(year)
    return frozenset(
        {
            date(year, 1, 1),  # New Year's Day
            easter - timedelta(days=2),  # Good Friday
            easter + timedelta(days=1),  # Easter Monday
            date(year, 5, 1),  # Labour Day
            date(year, 12, 25),  # Christmas Day
            date(year, 12, 26),  # Christmas Holiday
        }
    )


@lru_cache(maxsize=256)
def _us_govt_holidays_for_year(year: int) -> frozenset[date]:
    """US Government Bond market holidays (matches QuantLib UnitedStates.GovernmentBond)."""
    easter = _easter_sunday(year)
    good_friday = easter - timedelta(days=2)
    holidays = {
        _observed_sun_only(date(year, 1, 1)),  # New Year's Day (not observed on prior Dec 31)
        _nth_weekday(year, 1, 0, 3),  # MLK Day (3rd Mon Jan)
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday (3rd Mon Feb)
        _last_weekday(year, 5, 0),  # Memorial Day (last Mon May)
        _observed_us(date(year, 7, 4)),  # Independence Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day (1st Mon Sep)
        _nth_weekday(year, 10, 0, 2),  # Columbus Day (2nd Mon Oct)
        _observed_sun_only(date(year, 11, 11)),  # Veterans Day (Sat not observed on Fri)
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving (4th Thu Nov)
        _observed_us(date(year, 12, 25)),  # Christmas Day
    }
    # SIFMA/Treasury market remains open on Good Friday when it falls on the 1st Friday of April (NFP day).
    if not (good_friday.month == 4 and good_friday.day <= 7):
        holidays.add(good_friday)
    if year >= 2022:
        holidays.add(_observed_us(date(year, 6, 19)))  # Juneteenth
    return frozenset(holidays)


@lru_cache(maxsize=256)
def _india_fixed_holidays_for_year(year: int) -> frozenset[date]:
    """Fixed Indian national/bank holidays.

    Variable lunar/regional holidays (e.g. Diwali, Holi, Eid) should be passed
    explicitly via `custom_holidays` on the term sheet or `Calendar.with_holidays`.
    """
    return frozenset(
        {
            date(year, 1, 26),  # Republic Day
            date(year, 5, 1),  # Maharashtra Day / May Day
            date(year, 8, 15),  # Independence Day
            date(year, 10, 2),  # Gandhi Jayanti
            date(year, 12, 25),  # Christmas Day
        }
    )


_DEFAULT_WEEKENDS = frozenset({5, 6})  # Saturday, Sunday


@dataclass(frozen=True)
class Calendar:
    """Immutable holiday calendar with deterministic weekend and holiday checks."""

    name: str
    weekend_weekdays: frozenset[int] = _DEFAULT_WEEKENDS
    static_holidays: frozenset[date] = field(default_factory=frozenset)
    year_rule: Callable[[int], frozenset[date]] | None = field(
        default=None, compare=False, repr=False
    )

    def is_weekend(self, d: date) -> bool:
        day = _require_date(d)
        return day.weekday() in self.weekend_weekdays

    def is_holiday(self, d: date) -> bool:
        day = _require_date(d)
        if self.is_weekend(day):
            return True
        if day in self.static_holidays:
            return True
        if self.year_rule is not None and day in self.year_rule(day.year):
            return True
        return False

    def is_business_day(self, d: date) -> bool:
        return not self.is_holiday(d)

    def adjust(
        self,
        d: date,
        convention: BusinessDayConvention | str = BusinessDayConvention.MODIFIED_FOLLOWING,
    ) -> date:
        """Adjust a date to a business day under the given business-day rule."""
        day = _require_date(d)
        bdc = parse_business_day_convention(convention)

        if bdc == BusinessDayConvention.UNADJUSTED or self.is_business_day(day):
            return day

        if bdc == BusinessDayConvention.FOLLOWING:
            cur = day + timedelta(days=1)
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if bdc == BusinessDayConvention.PRECEDING:
            cur = day - timedelta(days=1)
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        # Modified Following: move forward unless that crosses into the next month.
        cur = day + timedelta(days=1)
        while not self.is_business_day(cur):
            cur += timedelta(days=1)
        if cur.month != day.month:
            cur = day - timedelta(days=1)
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
        return cur

    def advance(self, d: date, business_days: int) -> date:
        """Shift a date by `business_days` business days (positive, zero, or negative)."""
        cur = _require_date(d)
        if isinstance(business_days, bool) or not isinstance(business_days, int):
            raise ValueError(
                f"business_days must be an int, got {type(business_days).__name__}"
            )
        if business_days == 0:
            return cur

        step = 1 if business_days > 0 else -1
        remaining = abs(business_days)
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def is_end_of_month(self, d: date) -> bool:
        """Return True if no later date in the same month is a business day."""
        day = _require_date(d)
        cur = day + timedelta(days=1)
        while cur.month == day.month:
            if self.is_business_day(cur):
                return False
            cur += timedelta(days=1)
        return True

    def with_holidays(
        self, extra_holidays: Iterable[date], name: str | None = None
    ) -> Calendar:
        """Return a new Calendar augmented with extra holiday dates."""
        validated = frozenset(_require_date(h, "holiday") for h in extra_holidays)
        return Calendar(
            name=name or self.name,
            weekend_weekdays=self.weekend_weekdays,
            static_holidays=self.static_holidays | validated,
            year_rule=self.year_rule,
        )


_BUILTIN_CALENDARS: dict[str, Calendar] = {
    "NONE": Calendar(name="NONE", weekend_weekdays=frozenset()),
    "NULL": Calendar(name="NONE", weekend_weekdays=frozenset()),
    "UNADJUSTED": Calendar(name="NONE", weekend_weekdays=frozenset()),
    "WEEKENDS": Calendar(name="WEEKENDS"),
    "WEEKEND_ONLY": Calendar(name="WEEKENDS"),
    "TARGET": Calendar(name="TARGET", year_rule=_target_holidays_for_year),
    "EUR": Calendar(name="TARGET", year_rule=_target_holidays_for_year),
    "US": Calendar(name="US_GOVT", year_rule=_us_govt_holidays_for_year),
    "US_GOVT": Calendar(name="US_GOVT", year_rule=_us_govt_holidays_for_year),
    "USD": Calendar(name="US_GOVT", year_rule=_us_govt_holidays_for_year),
    "INDIA": Calendar(name="INDIA", year_rule=_india_fixed_holidays_for_year),
    "IN": Calendar(name="INDIA", year_rule=_india_fixed_holidays_for_year),
    "MUMBAI": Calendar(name="INDIA", year_rule=_india_fixed_holidays_for_year),
    "CUSTOM": Calendar(name="CUSTOM"),
}


def get_calendar(
    name: str | Calendar = "WEEKENDS",
    extra_holidays: Iterable[date] = (),
) -> Calendar:
    """Resolve a calendar name (or Calendar instance) and optionally add holidays."""
    if isinstance(name, Calendar):
        base = name
    elif isinstance(name, str):
        key = name.strip().upper().replace("-", "_").replace(" ", "_")
        if key not in _BUILTIN_CALENDARS:
            supported = ", ".join(
                sorted({"NONE", "WEEKENDS", "TARGET", "US_GOVT", "INDIA", "CUSTOM"})
            )
            raise ValueError(
                f"Unknown holiday calendar '{name}'. Supported: {supported}"
            )
        base = _BUILTIN_CALENDARS[key]
    else:
        raise ValueError(f"calendar must be a string or Calendar, got {type(name).__name__}")

    extras = tuple(extra_holidays)
    return base.with_holidays(extras) if extras else base
