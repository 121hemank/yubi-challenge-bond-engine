"""Tests for analytic risk, finite-difference parity, QuantLib parity, and KRDs."""

from __future__ import annotations

from datetime import date, timedelta

import QuantLib as ql
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention
from bondengine.curve import ZeroCurve
from bondengine.daycount import DayCount
from bondengine.risk import (
    compute_risk_metrics,
    convexity,
    dv01,
    finite_difference_risk,
    key_rate_durations,
    macaulay_duration,
    modified_duration,
)
from bondengine.termsheet import BondTermSheet, BondType


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _ql_dc(dc: DayCount) -> ql.DayCounter:
    return {
        DayCount.THIRTY_360_BOND: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.EurobondBasis),
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_365_FIXED: ql.Actual365Fixed(),
        DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
    }[dc]


def test_analytic_risk_matches_finite_difference() -> None:
    bonds = [
        (
            BondTermSheet(
                bond_id="FIXED-5Y",
                issue_date=date(2024, 1, 15),
                maturity_date=date(2029, 1, 15),
                face_value=100.0,
                coupon_rate=0.055,
                frequency=2,
                day_count=DayCount.ACT_ACT_ICMA,
                calendar="TARGET",
            ),
            date(2024, 9, 10),
            0.048,
        ),
        (
            BondTermSheet(
                bond_id="NEG-YIELD",
                issue_date=date(2024, 1, 15),
                maturity_date=date(2027, 1, 15),
                face_value=1000.0,
                coupon_rate=0.02,
                frequency=1,
                day_count=DayCount.THIRTY_360_BOND,
            ),
            date(2024, 7, 15),
            -0.015,
        ),
        (
            BondTermSheet(
                bond_id="ZCB-4Y",
                bond_type=BondType.ZERO,
                issue_date=date(2024, 1, 15),
                maturity_date=date(2028, 1, 15),
                face_value=100.0,
                coupon_rate=0.0,
                frequency=0,
                day_count=DayCount.ACT_365_FIXED,
                compounding_frequency=2,
            ),
            date(2024, 7, 15),
            0.05,
        ),
    ]

    for terms, settle, y in bonds:
        analytic = compute_risk_metrics(terms, y, settlement_date=settle)
        fd = finite_difference_risk(terms, y, bump_bp=0.5, settlement_date=settle)

        assert analytic.modified_duration == pytest.approx(fd["modified_duration"], abs=1e-6)
        assert analytic.convexity == pytest.approx(fd["convexity"], abs=1e-4)
        assert analytic.dv01 == pytest.approx(fd["dv01"], abs=1e-6)

        assert macaulay_duration(terms, y, settlement_date=settle) == pytest.approx(
            analytic.macaulay_duration, abs=1e-12
        )
        assert modified_duration(terms, y, settlement_date=settle) == pytest.approx(
            analytic.modified_duration, abs=1e-12
        )
        assert convexity(terms, y, settlement_date=settle) == pytest.approx(
            analytic.convexity, abs=1e-12
        )
        assert dv01(terms, y, settlement_date=settle) == pytest.approx(analytic.dv01, abs=1e-12)


@given(
    freq=st.sampled_from([1, 2, 4]),
    dc=st.sampled_from(
        [
            DayCount.THIRTY_360_BOND,
            DayCount.ACT_365_FIXED,
            DayCount.ACT_ACT_ICMA,
        ]
    ),
    coupon=st.floats(min_value=0.01, max_value=0.10, allow_nan=False, allow_infinity=False),
    ytm=st.floats(min_value=-0.02, max_value=0.12, allow_nan=False, allow_infinity=False),
    settle_days=st.integers(min_value=0, max_value=400),
)
@settings(max_examples=60)
def test_quantlib_risk_parity(
    freq: int, dc: DayCount, coupon: float, ytm: float, settle_days: int
) -> None:
    issue = date(2024, 1, 15)
    maturity = date(2029, 1, 15)
    settle = issue + timedelta(days=settle_days)

    terms = BondTermSheet(
        bond_id="RISK-QL",
        issue_date=issue,
        maturity_date=maturity,
        face_value=100.0,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        business_day_rule=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar="WEEKENDS",
    )
    metrics = compute_risk_metrics(terms, ytm, settlement_date=settle)

    ql_freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly}[freq]
    ql_dc = _ql_dc(dc)
    ql_sched = ql.Schedule(
        _to_ql_date(issue),
        _to_ql_date(maturity),
        ql.Period(ql_freq),
        ql.WeekendsOnly(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [coupon], ql_dc, ql.ModifiedFollowing)
    ql_settle = _to_ql_date(settle)

    ql_mac = ql.BondFunctions.duration(
        ql_bond, ytm, ql_dc, ql.Compounded, ql_freq, ql.Duration.Macaulay, ql_settle
    )
    ql_mod = ql.BondFunctions.duration(
        ql_bond, ytm, ql_dc, ql.Compounded, ql_freq, ql.Duration.Modified, ql_settle
    )
    ql_conv = ql.BondFunctions.convexity(
        ql_bond, ytm, ql_dc, ql.Compounded, ql_freq, ql_settle
    )

    assert metrics.macaulay_duration == pytest.approx(ql_mac, abs=1e-9)
    assert metrics.modified_duration == pytest.approx(ql_mod, abs=1e-9)
    assert metrics.convexity == pytest.approx(ql_conv, abs=1e-8)


def test_key_rate_durations_partition_of_unity() -> None:
    val = date(2024, 1, 15)
    curve = ZeroCurve.bootstrap_par_curve(
        val,
        pillars=["6M", "1Y", "2Y", "5Y", "10Y", "20Y"],
        par_rates=[0.041, 0.042, 0.044, 0.047, 0.050, 0.052],
        frequency=2,
    )
    terms = BondTermSheet(
        bond_id="KRD-7Y",
        issue_date=val,
        maturity_date=date(2031, 1, 15),
        face_value=100.0,
        coupon_rate=0.05,
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        settlement_lag=0,
    )
    # Include tenors (3.0, 7.0) not originally in curve pillars to verify tent grid merging.
    report = key_rate_durations(
        terms, curve, key_tenors=(0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0), bump_bp=1.0
    )

    krd_sum = sum(report.key_rate_durations.values())
    assert krd_sum == pytest.approx(report.effective_duration, abs=1e-5)
    assert report.key_rate_durations[7.0] > report.key_rate_durations[5.0] > 0.0
    assert abs(report.key_rate_durations[20.0]) < 1e-10

    # Zero-coupon bond at exact 5Y key tenor concentrates duration at 5.0Y
    zcb = BondTermSheet(
        bond_id="ZCB-5Y",
        bond_type=BondType.ZERO,
        issue_date=val,
        maturity_date=val + timedelta(days=365 * 5),
        face_value=100.0,
        coupon_rate=0.0,
        frequency=0,
        day_count=DayCount.ACT_365_FIXED,
        business_day_rule=BusinessDayConvention.UNADJUSTED,
        calendar="NONE",
        settlement_lag=0,
    )
    zcb_rep = key_rate_durations(zcb, curve, key_tenors=(1.0, 2.0, 5.0, 10.0), bump_bp=1.0)
    assert zcb_rep.key_rate_durations[5.0] == pytest.approx(5.0, abs=1e-3)
    assert abs(zcb_rep.key_rate_durations[2.0]) < 1e-6
    assert abs(zcb_rep.key_rate_durations[10.0]) < 1e-6
