"""Unit, property, and QuantLib-parity tests for bondengine.daycount."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import QuantLib as ql
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.daycount import DayCount, day_count, parse_day_count, year_fraction


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _ql_day_counter(conv: DayCount) -> ql.DayCounter:
    mapping = {
        DayCount.THIRTY_360_BOND: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.EurobondBasis),
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_365_FIXED: ql.Actual365Fixed(),
        DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
    }
    return mapping[conv]


# ---------------------------------------------------------------------------
# Hand-verified unit tests
# ---------------------------------------------------------------------------


def test_parse_day_count_aliases() -> None:
    assert parse_day_count("30/360") == DayCount.THIRTY_360_BOND
    assert parse_day_count(" 30/360 Bond Basis ") == DayCount.THIRTY_360_BOND
    assert parse_day_count("30E/360") == DayCount.THIRTY_E_360
    assert parse_day_count("ACT/360") == DayCount.ACT_360
    assert parse_day_count("Actual/365 Fixed") == DayCount.ACT_365_FIXED
    assert parse_day_count("act/act icma") == DayCount.ACT_ACT_ICMA
    assert parse_day_count(DayCount.ACT_360) == DayCount.ACT_360


@pytest.mark.parametrize(
    ("d1", "d2", "expected_bond", "expected_euro"),
    [
        (date(2023, 2, 28), date(2023, 3, 31), 33, 32),
        (date(2024, 2, 29), date(2024, 3, 31), 32, 31),
        (date(2024, 1, 30), date(2024, 3, 31), 60, 60),
        (date(2024, 1, 31), date(2024, 3, 31), 60, 60),
        (date(2024, 1, 31), date(2024, 2, 29), 29, 29),
        (date(2024, 5, 15), date(2024, 5, 15), 0, 0),
    ],
)
def test_thirty_360_edge_cases(
    d1: date, d2: date, expected_bond: int, expected_euro: int
) -> None:
    assert day_count(d1, d2, DayCount.THIRTY_360_BOND) == expected_bond
    assert day_count(d1, d2, DayCount.THIRTY_E_360) == expected_euro
    assert year_fraction(d1, d2, DayCount.THIRTY_360_BOND) == pytest.approx(expected_bond / 360.0)
    assert year_fraction(d1, d2, DayCount.THIRTY_E_360) == pytest.approx(expected_euro / 360.0)


def test_actual_360_and_365_leap_day() -> None:
    d1 = date(2024, 2, 28)
    d2 = date(2024, 3, 1)
    assert day_count(d1, d2, DayCount.ACT_360) == 2
    assert day_count(d1, d2, DayCount.ACT_365_FIXED) == 2
    assert year_fraction(d1, d2, DayCount.ACT_360) == pytest.approx(2.0 / 360.0)
    assert year_fraction(d1, d2, DayCount.ACT_365_FIXED) == pytest.approx(2.0 / 365.0)

    # Full leap year (2024 has 366 actual days)
    y_start, y_end = date(2024, 1, 1), date(2025, 1, 1)
    assert year_fraction(y_start, y_end, DayCount.ACT_365_FIXED) == pytest.approx(366.0 / 365.0)
    assert year_fraction(y_start, y_end, DayCount.ACT_360) == pytest.approx(366.0 / 360.0)


def test_icma_regular_and_stubs() -> None:
    ref_s = date(2024, 1, 15)
    ref_e = date(2024, 7, 15)

    # Regular semiannual period = exactly 0.5
    assert year_fraction(
        ref_s, ref_e, DayCount.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, frequency=2
    ) == pytest.approx(0.5)

    # Short stub: 2024-02-01 to 2024-07-15 = 165 days out of 182
    assert year_fraction(
        date(2024, 2, 1),
        ref_e,
        DayCount.ACT_ACT_ICMA,
        ref_start=ref_s,
        ref_end=ref_e,
        frequency=2,
    ) == pytest.approx(165.0 / (2.0 * 182.0))

    # Front long stub: 2023-10-15 to 2024-07-15 (92/184 in prior period + full ref period)
    assert year_fraction(
        date(2023, 10, 15),
        ref_e,
        DayCount.ACT_ACT_ICMA,
        ref_start=ref_s,
        ref_end=ref_e,
        frequency=2,
    ) == pytest.approx(0.75)

    # Back long stub: 2024-01-15 to 2024-10-15 (full ref period + 92/184 in next period)
    assert year_fraction(
        ref_s,
        date(2024, 10, 15),
        DayCount.ACT_ACT_ICMA,
        ref_start=ref_s,
        ref_end=ref_e,
        frequency=2,
    ) == pytest.approx(0.75)

    # Same start and end date
    assert year_fraction(
        ref_s, ref_s, DayCount.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, frequency=2
    ) == 0.0


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="on or after"):
        year_fraction(date(2024, 5, 2), date(2024, 5, 1), DayCount.ACT_365_FIXED)

    with pytest.raises(ValueError, match="datetime.date"):
        year_fraction(datetime(2024, 5, 1), date(2024, 5, 2), DayCount.ACT_365_FIXED)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported day count"):
        parse_day_count("ACT/365.25")

    with pytest.raises(ValueError, match="requires ref_start, ref_end, and frequency"):
        year_fraction(date(2024, 1, 15), date(2024, 7, 15), DayCount.ACT_ACT_ICMA)

    with pytest.raises(ValueError, match="requires ref_start, ref_end, and frequency"):
        year_fraction(
            date(2024, 1, 15),
            date(2024, 1, 15),
            DayCount.ACT_ACT_ICMA,
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
        )

    with pytest.raises(ValueError, match="strictly after"):
        year_fraction(
            date(2024, 1, 15),
            date(2024, 7, 15),
            DayCount.ACT_ACT_ICMA,
            ref_start=date(2024, 7, 15),
            ref_end=date(2024, 7, 15),
            frequency=2,
        )

    with pytest.raises(ValueError, match="frequency"):
        year_fraction(
            date(2024, 1, 15),
            date(2024, 7, 15),
            DayCount.ACT_ACT_ICMA,
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
            frequency=3,
        )

    with pytest.raises(ValueError, match="frequency"):
        year_fraction(
            date(2024, 1, 15),
            date(2024, 7, 15),
            DayCount.ACT_ACT_ICMA,
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
            frequency=True,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Property-based tests & QuantLib parity
# ---------------------------------------------------------------------------

_DATE_STRAT = st.dates(min_value=date(1990, 1, 1), max_value=date(2060, 12, 31))
_NON_ICMA_CONVENTIONS = st.sampled_from(
    [
        DayCount.THIRTY_360_BOND,
        DayCount.THIRTY_E_360,
        DayCount.ACT_360,
        DayCount.ACT_365_FIXED,
    ]
)


@given(d1=_DATE_STRAT, delta=st.integers(min_value=0, max_value=3650), conv=_NON_ICMA_CONVENTIONS)
@settings(max_examples=200)
def test_quantlib_parity_non_icma(d1: date, delta: int, conv: DayCount) -> None:
    d2 = d1 + timedelta(days=delta)
    ql_dc = _ql_day_counter(conv)

    ours_days = day_count(d1, d2, conv)
    ql_days = ql_dc.dayCount(_to_ql_date(d1), _to_ql_date(d2))
    assert ours_days == ql_days

    ours_yf = year_fraction(d1, d2, conv)
    ql_yf = ql_dc.yearFraction(_to_ql_date(d1), _to_ql_date(d2))
    assert ours_yf == pytest.approx(ql_yf, abs=1e-12)


@given(
    ref_year=st.integers(min_value=2000, max_value=2040),
    ref_month=st.integers(min_value=1, max_value=6),
    ref_day=st.integers(min_value=1, max_value=28),
    front_stub=st.booleans(),
    offset=st.integers(min_value=0, max_value=180),
    span=st.integers(min_value=0, max_value=360),
)
@settings(max_examples=200)
def test_quantlib_parity_icma_semiannual(
    ref_year: int,
    ref_month: int,
    ref_day: int,
    front_stub: bool,
    offset: int,
    span: int,
) -> None:
    ref_start = date(ref_year, ref_month, ref_day)
    ref_end = date(ref_year, ref_month + 6, ref_day)

    if front_stub:
        # QuantLib allows d1 <= ref_start and ref_start < d2 <= ref_end (front stub / partial).
        d2 = min(ref_end, ref_start + timedelta(days=max(1, offset)))
        d1 = d2 - timedelta(days=span)
        if d1 > ref_start:
            d1 = ref_start
    else:
        # QuantLib allows ref_start <= d1 < ref_end and d2 >= d1 (regular, short, or back stub).
        period_len = (ref_end - ref_start).days
        d1 = ref_start + timedelta(days=offset % period_len)
        d2 = d1 + timedelta(days=span)

    ours_yf = year_fraction(
        d1,
        d2,
        DayCount.ACT_ACT_ICMA,
        ref_start=ref_start,
        ref_end=ref_end,
        frequency=2,
    )
    ql_dc = _ql_day_counter(DayCount.ACT_ACT_ICMA)
    ql_yf = ql_dc.yearFraction(
        _to_ql_date(d1),
        _to_ql_date(d2),
        _to_ql_date(ref_start),
        _to_ql_date(ref_end),
    )
    assert ours_yf == pytest.approx(ql_yf, abs=1e-12)


@given(
    d1=_DATE_STRAT,
    span1=st.integers(min_value=0, max_value=1000),
    span2=st.integers(min_value=0, max_value=1000),
    conv=st.sampled_from([DayCount.ACT_360, DayCount.ACT_365_FIXED]),
)
@settings(max_examples=100)
def test_additivity_actual_conventions(d1: date, span1: int, span2: int, conv: DayCount) -> None:
    d2 = d1 + timedelta(days=span1)
    d3 = d2 + timedelta(days=span2)
    yf_total = year_fraction(d1, d3, conv)
    yf_parts = year_fraction(d1, d2, conv) + year_fraction(d2, d3, conv)
    assert yf_total == pytest.approx(yf_parts, abs=1e-12)


@given(
    offset1=st.integers(min_value=-180, max_value=180),
    span1=st.integers(min_value=0, max_value=200),
    span2=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=100)
def test_additivity_icma_fixed_reference(offset1: int, span1: int, span2: int) -> None:
    ref_start = date(2024, 1, 15)
    ref_end = date(2024, 7, 15)
    d1 = ref_start + timedelta(days=offset1)
    d2 = d1 + timedelta(days=span1)
    d3 = d2 + timedelta(days=span2)
    yf_total = year_fraction(
        d1, d3, DayCount.ACT_ACT_ICMA, ref_start=ref_start, ref_end=ref_end, frequency=2
    )
    yf_parts = year_fraction(
        d1, d2, DayCount.ACT_ACT_ICMA, ref_start=ref_start, ref_end=ref_end, frequency=2
    ) + year_fraction(
        d2, d3, DayCount.ACT_ACT_ICMA, ref_start=ref_start, ref_end=ref_end, frequency=2
    )
    assert yf_total == pytest.approx(yf_parts, abs=1e-12)
