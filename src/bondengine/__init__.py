"""High-precision deterministic fixed-income bond pricing engine."""

from bondengine.calendars import (
    BusinessDayConvention,
    Calendar,
    get_calendar,
    parse_business_day_convention,
)
from bondengine.daycount import DayCount, day_count, parse_day_count, year_fraction
from bondengine.pricing import (
    CashFlowRow,
    PricingResult,
    SolverConvergenceError,
    accrued_interest,
    build_cash_flows,
    generate_bond_schedule,
    price_bond,
    price_from_yield,
    resolve_settlement_date,
    yield_to_maturity,
)
from bondengine.rounding import (
    PRICE_DECIMALS,
    RATE_DECIMALS,
    format_price,
    format_rate,
    round_price,
    round_rate,
)
from bondengine.schedule import (
    CouponPeriod,
    Schedule,
    StubType,
    generate_schedule,
    parse_stub_type,
)
from bondengine.termsheet import (
    AmortizationStep,
    BondTermSheet,
    BondType,
    CallOption,
    RedemptionType,
)

__all__ = [
    "AmortizationStep",
    "BondTermSheet",
    "BondType",
    "BusinessDayConvention",
    "Calendar",
    "CallOption",
    "CashFlowRow",
    "CouponPeriod",
    "DayCount",
    "PRICE_DECIMALS",
    "PricingResult",
    "RATE_DECIMALS",
    "RedemptionType",
    "Schedule",
    "SolverConvergenceError",
    "StubType",
    "accrued_interest",
    "build_cash_flows",
    "day_count",
    "format_price",
    "format_rate",
    "generate_bond_schedule",
    "generate_schedule",
    "get_calendar",
    "parse_business_day_convention",
    "parse_day_count",
    "parse_stub_type",
    "price_bond",
    "price_from_yield",
    "resolve_settlement_date",
    "round_price",
    "round_rate",
    "year_fraction",
    "yield_to_maturity",
]
