"""Tests for ZeroCurve bootstrapping, log-linear DF interpolation, and Z-spread."""

from __future__ import annotations

import math
from datetime import date, timedelta

import QuantLib as ql
import numpy as np
import pytest

from bondengine.calendars import BusinessDayConvention
from bondengine.curve import ZeroCurve, parse_tenor_years
from bondengine.daycount import DayCount
from bondengine.pricing import (
    SolverConvergenceError,
    price_from_curve,
    z_spread,
)
from bondengine.termsheet import BondTermSheet


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def test_zero_curve_log_linear_and_extrapolation() -> None:
    val = date(2024, 1, 15)
    # Continuous zero rates at 1Y (4%) and 3Y (6%)
    curve = ZeroCurve.from_zero_rates(
        val,
        pillars=["1Y", "3Y"],
        zero_rates=[0.04, 0.06],
        compounding=0,
    )
    # Short end (0 < t < 1.0): flat zero rate r_1 = 0.04
    assert curve.zero_rate(0.5, compounding=0) == pytest.approx(0.04, abs=1e-12)
    assert curve.discount_factor(0.5) == pytest.approx(math.exp(-0.04 * 0.5), abs=1e-12)

    # Interior (t = 2.0): log-linear DF between t=1 and t=3
    df1 = math.exp(-0.04 * 1.0)
    df3 = math.exp(-0.06 * 3.0)
    expected_df2 = math.exp(0.5 * (math.log(df1) + math.log(df3)))
    assert curve.discount_factor(2.0) == pytest.approx(expected_df2, abs=1e-12)

    # Long end (t = 5.0 > 3.0): flat instantaneous forward from [1Y, 3Y]
    f_last = -(math.log(df3) - math.log(df1)) / (3.0 - 1.0)
    expected_df5 = df3 * math.exp(-f_last * (5.0 - 3.0))
    assert curve.discount_factor(5.0) == pytest.approx(expected_df5, abs=1e-12)
    assert curve.forward_rate(3.0, 5.0, compounding=0) == pytest.approx(f_last, abs=1e-12)


def test_quantlib_discount_curve_parity() -> None:
    val = date(2024, 1, 15)
    dates = [date(2024, 7, 15), date(2025, 1, 15), date(2026, 1, 15), date(2029, 1, 15)]
    dfs = [0.978, 0.955, 0.910, 0.785]

    our_curve = ZeroCurve.from_discount_factors(val, dates, dfs, day_count=DayCount.ACT_365_FIXED)
    ql_dates = [_to_ql_date(val)] + [_to_ql_date(d) for d in dates]
    ql_dfs = [1.0] + dfs
    ql_curve = ql.DiscountCurve(ql_dates, ql_dfs, ql.Actual365Fixed())
    ql_curve.enableExtrapolation()

    for offset_days in [30, 182, 270, 500, 1100, 1826, 2500]:
        q_date = val + timedelta(days=offset_days)
        assert our_curve.discount_factor(q_date) == pytest.approx(
            ql_curve.discount(_to_ql_date(q_date)), abs=1e-12
        )


def test_bootstrap_par_curve_reprices_all_pillars_to_par() -> None:
    val = date(2024, 1, 15)
    pillars = ["3M", "6M", "1Y", "2Y", "5Y", "10Y", "30Y"]
    par_rates = [0.041, 0.042, 0.0435, 0.045, 0.048, 0.051, 0.054]

    curve = ZeroCurve.bootstrap_par_curve(val, pillars, par_rates, frequency=2)

    # Verify every input par instrument reprices to exact 1.0 under the final curve.
    for tenor_str, rate in zip(pillars, par_rates):
        mat_t = parse_tenor_years(tenor_str)
        if mat_t <= 0.5 + 1e-9:
            pv = (1.0 + rate * mat_t) * curve.discount_factor(mat_t)
        else:
            steps = []
            cur = mat_t
            while cur > 1e-9:
                steps.append(cur)
                cur -= 0.5
            cf_t = np.array(sorted(steps), dtype=np.float64)
            alphas = np.empty_like(cf_t)
            alphas[0] = cf_t[0]
            alphas[1:] = np.diff(cf_t)
            amts = rate * alphas
            amts[-1] += 1.0
            pv = float(np.dot(amts, curve.discount_factors_at(cf_t)))
        assert pv == pytest.approx(1.0, abs=1e-12)

    # Also test date-based par bootstrap
    date_pillars = [date(2024, 7, 15), date(2025, 1, 15), date(2026, 1, 15)]
    date_curve = ZeroCurve.bootstrap_par_curve(val, date_pillars, [0.045, 0.047, 0.050], frequency=2)
    assert 0.85 < date_curve.discount_factor(date(2026, 1, 15)) < 0.95


def test_curve_json_round_trip_and_validation() -> None:
    par_json = """
    {
      "type": "par",
      "valuation_date": "2024-01-15",
      "day_count": "Actual/365 Fixed",
      "frequency": 2,
      "pillars": ["6M", "1Y", "2Y", "5Y"],
      "par_rates": [0.045, 0.046, 0.048, 0.052]
    }
    """
    c = ZeroCurve.from_json(par_json)
    assert len(c.times) == 4
    assert c.discount_factor(2.0) < c.discount_factor(1.0)

    with pytest.raises(ValueError, match="Actual/Actual ICMA"):
        ZeroCurve.from_zero_rates(date(2024, 1, 15), ["1Y"], [0.05], day_count=DayCount.ACT_ACT_ICMA)
    with pytest.raises(ValueError, match="strictly increasing"):
        ZeroCurve(date(2024, 1, 15), np.array([1.0, 1.0]), np.array([0.95, 0.90]))
    with pytest.raises(ValueError, match="strictly positive"):
        ZeroCurve(date(2024, 1, 15), np.array([1.0]), np.array([0.0]))


def test_z_spread_round_trip_and_quantlib_parity() -> None:
    val = date(2024, 7, 15)
    ql.Settings.instance().evaluationDate = _to_ql_date(val)

    curve = ZeroCurve.from_zero_rates(
        val,
        pillars=["1Y", "2Y", "5Y", "10Y"],
        zero_rates=[0.04, 0.042, 0.045, 0.048],
        day_count=DayCount.ACT_365_FIXED,
        compounding=0,
    )
    terms = BondTermSheet(
        bond_id="CORP-5Y",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        face_value=100.0,
        coupon_rate=0.055,
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        business_day_rule=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar="TARGET",
        settlement_lag=0,
    )

    # Round-trip test for positive and negative Z-spreads
    for spread in (-0.0045, 0.0, 0.0125):
        priced = price_from_curve(terms, curve, z_spread_value=spread, settlement_date=val)
        solved_z = z_spread(terms, curve, clean_price=priced.clean_price, settlement_date=val)
        assert solved_z == pytest.approx(spread, abs=1e-11)

    # Parity with QuantLib BondFunctions.zSpread (both Continuous and Semiannual)
    ql_dates = [_to_ql_date(val)] + [
        _to_ql_date(val + timedelta(days=int(round(t * 365)))) for t in curve.times
    ]
    # Build matching QuantLib ZeroCurve on exact pillar dates
    exact_dates = [date(2025, 7, 15), date(2026, 7, 15), date(2029, 7, 15), date(2034, 7, 15)]
    exact_zeros = [0.04, 0.042, 0.045, 0.048]
    c_exact = ZeroCurve.from_zero_rates(
        val, exact_dates, exact_zeros, day_count=DayCount.ACT_365_FIXED, compounding=0
    )
    ql_curve = ql.DiscountCurve(
        [_to_ql_date(val)] + [_to_ql_date(d) for d in exact_dates],
        [1.0] + [float(df) for df in c_exact.discount_factors],
        ql.Actual365Fixed(),
    )
    ql_curve.enableExtrapolation()

    ql_sched = ql.Schedule(
        _to_ql_date(terms.issue_date),
        _to_ql_date(terms.maturity_date),
        ql.Period(ql.Semiannual),
        ql.TARGET(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(
        0,
        100.0,
        ql_sched,
        [0.055],
        ql.ActualActual(ql.ActualActual.ISMA),
        ql.ModifiedFollowing,
    )

    clean_px = 102.25
    our_z_cont = z_spread(terms, c_exact, clean_price=clean_px, settlement_date=val, compounding=0)
    ql_z_cont = ql.BondFunctions.zSpread(
        ql_bond,
        ql.BondPrice(clean_px, ql.BondPrice.Clean),
        ql_curve,
        ql.Actual365Fixed(),
        ql.Continuous,
        ql.Semiannual,
        _to_ql_date(val),
    )
    assert our_z_cont == pytest.approx(ql_z_cont, abs=1e-9)

    our_z_semi = z_spread(terms, c_exact, clean_price=clean_px, settlement_date=val, compounding=2)
    ql_z_semi = ql.BondFunctions.zSpread(
        ql_bond,
        ql.BondPrice(clean_px, ql.BondPrice.Clean),
        ql_curve,
        ql.Actual365Fixed(),
        ql.Compounded,
        ql.Semiannual,
        _to_ql_date(val),
    )
    assert our_z_semi == pytest.approx(ql_z_semi, abs=1e-9)

    # Test T+2 settlement after curve.valuation_date
    terms_t2 = BondTermSheet(
        bond_id="CORP-5Y-T2",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        face_value=100.0,
        coupon_rate=0.055,
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        business_day_rule=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar="TARGET",
        settlement_lag=2,
    )
    res_t2 = price_from_curve(terms_t2, c_exact, z_spread_value=0.005, valuation_date=val)
    assert res_t2.settlement_date == date(2024, 7, 17)
    z_t2 = z_spread(terms_t2, c_exact, clean_price=res_t2.clean_price, valuation_date=val)
    assert z_t2 == pytest.approx(0.005, abs=1e-11)

    with pytest.raises(SolverConvergenceError, match="strictly positive"):
        z_spread(terms, c_exact, dirty_price=0.0, settlement_date=val)
