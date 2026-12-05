"""Centralized output rounding and formatting policy.

All internal calculations run in full IEEE-754 float64 precision.
Rounding is applied solely at serialized/formatted output boundaries.
"""

PRICE_DECIMALS: int = 6
RATE_DECIMALS: int = 8


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def round_price(value: float) -> float:
    """Round prices, accrued interest, and cash-flow amounts to 6 decimal places."""
    return _clean_zero(round(float(value), PRICE_DECIMALS))


def round_rate(value: float) -> float:
    """Round yields, spreads, and rate sensitivities to 8 decimal places."""
    return _clean_zero(round(float(value), RATE_DECIMALS))


def format_price(value: float) -> str:
    """Format a price-like quantity deterministically to 6 decimal places."""
    return f"{round_price(value):.{PRICE_DECIMALS}f}"


def format_rate(value: float) -> str:
    """Format a yield or spread deterministically to 8 decimal places."""
    return f"{round_rate(value):.{RATE_DECIMALS}f}"
