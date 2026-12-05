"""Tests for the centralized output rounding policy."""

from __future__ import annotations

import math

from bondengine.rounding import (
    PRICE_DECIMALS,
    RATE_DECIMALS,
    format_price,
    format_rate,
    round_price,
    round_rate,
)


def test_rounding_decimals_constants() -> None:
    assert PRICE_DECIMALS == 6
    assert RATE_DECIMALS == 8


def test_round_price_and_rate() -> None:
    assert round_price(101.123456789) == 101.123457
    assert round_rate(0.05251234567) == 0.05251235


def test_negative_zero_normalized() -> None:
    neg_zero_price = round_price(-1e-12)
    neg_zero_rate = round_rate(-1e-12)
    assert neg_zero_price == 0.0
    assert neg_zero_rate == 0.0
    assert not math.copysign(1.0, neg_zero_price) < 0
    assert not math.copysign(1.0, neg_zero_rate) < 0
    assert format_price(-1e-12) == "0.000000"
    assert format_rate(-1e-12) == "0.00000000"
