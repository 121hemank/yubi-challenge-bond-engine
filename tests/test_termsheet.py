"""Tests for bondengine.termsheet JSON parsing and strict validation."""

from __future__ import annotations

import json
from datetime import date

import pytest

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCount
from bondengine.termsheet import BondTermSheet, BondType, RedemptionType


def _valid_fixed_dict() -> dict:
    return {
        "bond_id": "UST-5Y",
        "bond_type": "fixed",
        "face_value": 100.0,
        "issue_date": "2024-01-15",
        "maturity_date": "2029-01-15",
        "coupon_rate": 0.05,
        "frequency": 2,
        "day_count": "Actual/Actual ICMA",
        "business_day_rule": "Modified Following",
        "calendar": "US_GOVT",
        "settlement_lag": 1,
        "redemption_type": "bullet",
    }


def test_fixed_and_zero_round_trip_json() -> None:
    raw = json.dumps(_valid_fixed_dict())
    ts = BondTermSheet.from_json(raw)
    assert ts.bond_id == "UST-5Y"
    assert ts.bond_type == BondType.FIXED
    assert ts.day_count == DayCount.ACT_ACT_ICMA
    assert ts.business_day_rule == BusinessDayConvention.MODIFIED_FOLLOWING
    assert ts.issue_date == date(2024, 1, 15)

    # Byte-identical deterministic serialization round-trip
    ts2 = BondTermSheet.from_json(ts.to_json())
    assert ts2 == ts
    assert ts.to_json() == ts2.to_json()

    zero = BondTermSheet.from_dict(
        {
            "bond_id": "ZCB-2Y",
            "bond_type": "zero",
            "face_value": 1000.0,
            "issue_date": "2024-02-01",
            "maturity_date": "2026-02-01",
            "frequency": 0,
            "day_count": "Actual/365 Fixed",
        }
    )
    assert zero.bond_type == BondType.ZERO
    assert zero.coupon_rate == 0.0
    assert zero.redemption_type == RedemptionType.BULLET


def test_amortising_and_callable_validation() -> None:
    amort = BondTermSheet.from_dict(
        {
            "bond_id": "AMORT-3Y",
            "bond_type": "amortising",
            "face_value": 100.0,
            "issue_date": "2024-01-15",
            "maturity_date": "2027-01-15",
            "coupon_rate": 0.06,
            "frequency": 1,
            "day_count": "30/360 Bond Basis",
            "redemption_type": "amortising",
            "amortization_schedule": [
                {"date": "2025-01-15", "amount": 30.0},
                {"date": "2026-01-15", "amount": 30.0},
                {"date": "2027-01-15", "amount": 40.0},
            ],
        }
    )
    assert sum(s.amount for s in amort.amortization_schedule) == pytest.approx(100.0)

    callable_bond = BondTermSheet.from_dict(
        {
            "bond_id": "CALL-5Y",
            "bond_type": "callable",
            "face_value": 100.0,
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "coupon_rate": 0.065,
            "frequency": 2,
            "day_count": "30/360 Bond Basis",
            "call_schedule": [
                {"call_date": "2026-01-15", "call_price": 102.0},
                {"call_date": "2027-01-15", "call_price": 101.0},
            ],
        }
    )
    assert len(callable_bond.call_schedule) == 2


@pytest.mark.parametrize(
    ("mutator", "error_substr"),
    [
        (lambda d: d.__setitem__("typo_field", 123), "Unknown term sheet field"),
        (lambda d: d.pop("coupon_rate"), "coupon_rate"),
        (lambda d: d.pop("issue_date"), "issue_date"),
        (lambda d: d.__setitem__("face_value", -100.0), "strictly positive"),
        (lambda d: d.__setitem__("face_value", True), "finite number"),
        (lambda d: d.__setitem__("coupon_rate", float("nan")), "finite"),
        (lambda d: d.__setitem__("coupon_rate", -0.01), "negative"),
        (lambda d: d.__setitem__("frequency", 3), "frequency"),
        (lambda d: d.__setitem__("settlement_lag", -1), "non-negative"),
        (lambda d: d.__setitem__("maturity_date", "2024-01-15"), "strictly after"),
        (lambda d: d.__setitem__("issue_date", "15-01-2024"), "YYYY-MM-DD"),
        (lambda d: d.__setitem__("bond_type", "zero"), "frequency=0"),
    ],
)
def test_strict_validation_errors(mutator, error_substr: str) -> None:
    payload = _valid_fixed_dict()
    mutator(payload)
    with pytest.raises(ValueError, match=error_substr):
        BondTermSheet.from_dict(payload)


def test_amortising_and_callable_validation_errors() -> None:
    bad_sum = _valid_fixed_dict()
    bad_sum["bond_type"] = "amortising"
    bad_sum["redemption_type"] = "amortising"
    bad_sum["amortization_schedule"] = [
        {"date": "2025-01-15", "amount": 40.0},
        {"date": "2029-01-15", "amount": 50.0},
    ]
    with pytest.raises(ValueError, match="must equal face_value"):
        BondTermSheet.from_dict(bad_sum)

    bad_call = _valid_fixed_dict()
    bad_call["bond_type"] = "callable"
    bad_call["call_schedule"] = [{"call_date": "2029-01-15", "call_price": 100.0}]
    with pytest.raises(ValueError, match="strictly inside"):
        BondTermSheet.from_dict(bad_call)
