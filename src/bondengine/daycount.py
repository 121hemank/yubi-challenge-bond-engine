"""Day-count conventions and year-fraction calculations.

Supported conventions:
- 30/360 Bond Basis (ISDA 2006)
- 30E/360 (Eurobond Basis)
- Actual/360
- Actual/365 Fixed
- Actual/Actual ICMA (requires ref_start, ref_end, and frequency)
"""

from __future__ import annotations

import calendar
from datetime import date, datetime
from enum import Enum

_VALID_FREQUENCIES = frozenset({1, 2, 4, 12})


class DayCount(str, Enum):
    """Supported day-count conventions."""

    THIRTY_360_BOND = "30/360 Bond Basis"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "Actual/360"
    ACT_365_FIXED = "Actual/365 Fixed"
    ACT_ACT_ICMA = "Actual/Actual ICMA"


_ALIASES: dict[str, DayCount] = {
    "30/360": DayCount.THIRTY_360_BOND,
    "30/360 bond basis": DayCount.THIRTY_360_BOND,
    "30/360 isda": DayCount.THIRTY_360_BOND,
    "thirty360": DayCount.THIRTY_360_BOND,
    "30e/360": DayCount.THIRTY_E_360,
    "30e/360 eurobond": DayCount.THIRTY_E_360,
    "eurobond": DayCount.THIRTY_E_360,
    "actual/360": DayCount.ACT_360,
    "act/360": DayCount.ACT_360,
    "actual/365": DayCount.ACT_365_FIXED,
    "actual/365 fixed": DayCount.ACT_365_FIXED,
    "act/365": DayCount.ACT_365_FIXED,
    "act/365f": DayCount.ACT_365_FIXED,
    "actual/actual icma": DayCount.ACT_ACT_ICMA,
    "act/act icma": DayCount.ACT_ACT_ICMA,
    "actual/actual": DayCount.ACT_ACT_ICMA,
    "act/act": DayCount.ACT_ACT_ICMA,
}


def parse_day_count(value: DayCount | str) -> DayCount:
    """Parse a DayCount enum or canonical/alias string into a DayCount."""
    if isinstance(value, DayCount):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Day count must be a string or DayCount, got {type(value).__name__}")
    key = " ".join(value.strip().lower().split())
    if key not in _ALIASES:
        supported = ", ".join(dc.value for dc in DayCount)
        raise ValueError(f"Unsupported day count '{value}'. Supported: {supported}")
    return _ALIASES[key]


def _require_date(value: object, name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{name} must be a datetime.date, got {type(value).__name__}")
    return value


def _validate_range(start: date, end: date) -> tuple[date, date]:
    s = _require_date(start, "start")
    e = _require_date(end, "end")
    if e < s:
        raise ValueError(f"end date ({e.isoformat()}) must be on or after start date ({s.isoformat()})")
    return s, e


def _is_eom(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def _shift_months(anchor: date, months: int, preserve_eom: bool) -> date:
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = calendar.monthrange(year, month)[1]
    day = last_day if preserve_eom else min(anchor.day, last_day)
    return date(year, month, day)


def _thirty_360_days(start: date, end: date, eurobond: bool) -> int:
    d1 = 30 if start.day == 31 else start.day
    if eurobond:
        d2 = 30 if end.day == 31 else end.day
    else:
        d2 = 30 if (end.day == 31 and d1 >= 30) else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _icma_year_fraction(
    start: date,
    end: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int | None,
) -> float:
    if ref_start is None or ref_end is None or frequency is None:
        raise ValueError(
            "Actual/Actual ICMA requires ref_start, ref_end, and frequency"
        )
    r_start = _require_date(ref_start, "ref_start")
    r_end = _require_date(ref_end, "ref_end")
    if r_end <= r_start:
        raise ValueError(
            f"ref_end ({r_end.isoformat()}) must be strictly after ref_start ({r_start.isoformat()})"
        )
    if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency not in _VALID_FREQUENCIES:
        raise ValueError(
            f"frequency must be one of {sorted(_VALID_FREQUENCIES)}, got {frequency!r}"
        )

    if start == end:
        return 0.0

    # Fast path for regular periods and short stubs contained in [ref_start, ref_end].
    if start >= r_start and end <= r_end:
        return (end - start).days / (frequency * (r_end - r_start).days)

    # General path for long stubs or multi-period spans using notional coupon periods.
    period_months = 12 // frequency
    preserve_eom = _is_eom(r_start) and _is_eom(r_end)
    total = 0.0

    # 1. Periods before ref_start (k = -1, -2, ...).
    if start < r_start:
        k = -1
        hi = r_start
        while start < hi:
            lo = _shift_months(r_start, k * period_months, preserve_eom)
            overlap_start = max(start, lo)
            overlap_end = min(end, hi)
            if overlap_end > overlap_start:
                total += (overlap_end - overlap_start).days / (frequency * (hi - lo).days)
            hi = lo
            k -= 1

    # 2. The reference period [ref_start, ref_end] itself.
    overlap_start = max(start, r_start)
    overlap_end = min(end, r_end)
    if overlap_end > overlap_start:
        total += (overlap_end - overlap_start).days / (frequency * (r_end - r_start).days)

    # 3. Periods after ref_end (k = 1, 2, ...).
    if end > r_end:
        k = 1
        lo = r_end
        while end > lo:
            hi = _shift_months(r_end, k * period_months, preserve_eom)
            overlap_start = max(start, lo)
            overlap_end = min(end, hi)
            if overlap_end > overlap_start:
                total += (overlap_end - overlap_start).days / (frequency * (hi - lo).days)
            lo = hi
            k += 1

    return total


def day_count(start: date, end: date, convention: DayCount | str) -> int:
    """Return the integer day count between start and end under the given convention."""
    s, e = _validate_range(start, end)
    conv = parse_day_count(convention)

    if conv == DayCount.THIRTY_360_BOND:
        return _thirty_360_days(s, e, eurobond=False)
    if conv == DayCount.THIRTY_E_360:
        return _thirty_360_days(s, e, eurobond=True)
    return (e - s).days


def year_fraction(
    start: date,
    end: date,
    convention: DayCount | str,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Compute the year fraction between start and end for a day-count convention.

    For Actual/Actual ICMA, ref_start, ref_end, and frequency (1, 2, 4, or 12)
    are mandatory and a ValueError is raised if any are omitted.
    """
    s, e = _validate_range(start, end)
    conv = parse_day_count(convention)

    if conv == DayCount.THIRTY_360_BOND:
        return _thirty_360_days(s, e, eurobond=False) / 360.0
    if conv == DayCount.THIRTY_E_360:
        return _thirty_360_days(s, e, eurobond=True) / 360.0
    if conv == DayCount.ACT_360:
        return (e - s).days / 360.0
    if conv == DayCount.ACT_365_FIXED:
        return (e - s).days / 365.0
    return _icma_year_fraction(s, e, ref_start, ref_end, frequency)
