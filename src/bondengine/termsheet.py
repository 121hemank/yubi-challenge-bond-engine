"""Bond term sheet schema and strict JSON validation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any

from bondengine.calendars import (
    BusinessDayConvention,
    Calendar,
    get_calendar,
    parse_business_day_convention,
)
from bondengine.daycount import DayCount, parse_day_count
from bondengine.schedule import StubType, parse_stub_type

_VALID_COUPON_FREQUENCIES = frozenset({1, 2, 4, 12})


class BondType(str, Enum):
    """Supported bond instrument types."""

    FIXED = "fixed"
    ZERO = "zero"
    AMORTISING = "amortising"
    FLOATING = "floating"
    CALLABLE = "callable"


class RedemptionType(str, Enum):
    """Principal redemption structure."""

    BULLET = "bullet"
    AMORTISING = "amortising"


def parse_bond_type(value: BondType | str) -> BondType:
    if isinstance(value, BondType):
        return value
    if not isinstance(value, str):
        raise ValueError(f"bond_type must be a string, got {type(value).__name__}")
    key = value.strip().lower()
    mapping = {
        "fixed": BondType.FIXED,
        "zero": BondType.ZERO,
        "zero_coupon": BondType.ZERO,
        "zero-coupon": BondType.ZERO,
        "amortising": BondType.AMORTISING,
        "amortizing": BondType.AMORTISING,
        "floating": BondType.FLOATING,
        "frn": BondType.FLOATING,
        "callable": BondType.CALLABLE,
    }
    if key not in mapping:
        supported = ", ".join(b.value for b in BondType)
        raise ValueError(f"Unsupported bond_type '{value}'. Supported: {supported}")
    return mapping[key]


def parse_redemption_type(value: RedemptionType | str) -> RedemptionType:
    if isinstance(value, RedemptionType):
        return value
    if not isinstance(value, str):
        raise ValueError(f"redemption_type must be a string, got {type(value).__name__}")
    key = value.strip().lower()
    mapping = {
        "bullet": RedemptionType.BULLET,
        "amortising": RedemptionType.AMORTISING,
        "amortizing": RedemptionType.AMORTISING,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported redemption_type '{value}'. Supported: bullet, amortising"
        )
    return mapping[key]


def _parse_iso_date(value: Any, field_name: str) -> date:
    if isinstance(value, date):
        from datetime import datetime

        if isinstance(value, datetime):
            raise ValueError(f"{field_name} must be an ISO date string (YYYY-MM-DD), not datetime")
        return value
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be an ISO date string (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} '{value}': expected YYYY-MM-DD") from exc


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return out


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class AmortizationStep:
    """Scheduled principal repayment on a specific date."""

    date: date
    amount: float

    def __post_init__(self) -> None:
        amt = _require_finite_float(self.amount, "amortization_schedule[].amount")
        if amt <= 0.0:
            raise ValueError("amortization_schedule[].amount must be strictly positive")
        object.__setattr__(self, "amount", amt)


@dataclass(frozen=True)
class CallOption:
    """Issuer call date and clean call price (in face_value currency units)."""

    call_date: date
    call_price: float

    def __post_init__(self) -> None:
        price = _require_finite_float(self.call_price, "call_schedule[].call_price")
        if price <= 0.0:
            raise ValueError("call_schedule[].call_price must be strictly positive")
        object.__setattr__(self, "call_price", price)


_ALLOWED_FIELDS = frozenset(
    {
        "bond_id",
        "bond_type",
        "face_value",
        "issue_date",
        "maturity_date",
        "coupon_rate",
        "frequency",
        "day_count",
        "business_day_rule",
        "calendar",
        "custom_holidays",
        "settlement_lag",
        "redemption_type",
        "amortization_schedule",
        "call_schedule",
        "stub_type",
        "end_of_month",
        "accrual_adjusted",
        "first_coupon_date",
        "penultimate_coupon_date",
        "floating_spread",
        "compounding_frequency",
    }
)


@dataclass(frozen=True)
class BondTermSheet:
    """Validated, immutable bond term sheet."""

    issue_date: date
    maturity_date: date
    face_value: float = 100.0
    coupon_rate: float = 0.0
    frequency: int = 2
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    business_day_rule: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: str = "WEEKENDS"
    custom_holidays: tuple[date, ...] = ()
    settlement_lag: int = 2
    bond_id: str = "BOND"
    bond_type: BondType = BondType.FIXED
    redemption_type: RedemptionType = RedemptionType.BULLET
    amortization_schedule: tuple[AmortizationStep, ...] = ()
    call_schedule: tuple[CallOption, ...] = ()
    stub_type: StubType = StubType.SHORT_FRONT
    end_of_month: bool = False
    accrual_adjusted: bool = False
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    floating_spread: float = 0.0
    compounding_frequency: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.bond_id, str) or not self.bond_id.strip():
            raise ValueError("bond_id must be a non-empty string")

        btype = parse_bond_type(self.bond_type)
        rtype = parse_redemption_type(self.redemption_type)
        dc = parse_day_count(self.day_count)
        bdc = parse_business_day_convention(self.business_day_rule)
        stub = parse_stub_type(self.stub_type)

        issue = _parse_iso_date(self.issue_date, "issue_date")
        maturity = _parse_iso_date(self.maturity_date, "maturity_date")
        if maturity <= issue:
            raise ValueError(
                f"maturity_date ({maturity.isoformat()}) must be strictly after issue_date ({issue.isoformat()})"
            )

        face = _require_finite_float(self.face_value, "face_value")
        if face <= 0.0:
            raise ValueError(f"face_value must be strictly positive, got {face}")

        coupon = _require_finite_float(self.coupon_rate, "coupon_rate")
        if coupon < 0.0:
            raise ValueError(f"coupon_rate cannot be negative, got {coupon}")

        freq = _require_int(self.frequency, "frequency")
        if btype == BondType.ZERO or freq == 0:
            if freq != 0:
                raise ValueError(
                    f"Zero-coupon bond must have frequency=0, got {freq}"
                )
            if coupon != 0.0:
                raise ValueError(
                    f"Zero-coupon bond must have coupon_rate=0.0, got {coupon}"
                )
            btype = BondType.ZERO
        else:
            if freq not in _VALID_COUPON_FREQUENCIES:
                raise ValueError(
                    f"frequency must be one of {sorted(_VALID_COUPON_FREQUENCIES)} (or 0 for zero-coupon), got {freq}"
                )

        lag = _require_int(self.settlement_lag, "settlement_lag")
        if lag < 0:
            raise ValueError(f"settlement_lag must be non-negative, got {lag}")

        # Validate calendar name and custom holiday dates.
        holidays = tuple(
            sorted({_parse_iso_date(h, "custom_holidays[]") for h in self.custom_holidays})
        )
        cal_obj = get_calendar(self.calendar, extra_holidays=holidays)

        eom = _require_bool(self.end_of_month, "end_of_month")
        acc_adj = _require_bool(self.accrual_adjusted, "accrual_adjusted")

        first_cpn = (
            _parse_iso_date(self.first_coupon_date, "first_coupon_date")
            if self.first_coupon_date is not None
            else None
        )
        penult_cpn = (
            _parse_iso_date(self.penultimate_coupon_date, "penultimate_coupon_date")
            if self.penultimate_coupon_date is not None
            else None
        )

        spread = _require_finite_float(self.floating_spread, "floating_spread")

        comp_freq = self.compounding_frequency
        if comp_freq is not None:
            comp_freq = _require_int(comp_freq, "compounding_frequency")
            if comp_freq not in _VALID_COUPON_FREQUENCIES:
                raise ValueError(
                    f"compounding_frequency must be one of {sorted(_VALID_COUPON_FREQUENCIES)}, got {comp_freq}"
                )

        # Redemption / amortization validation.
        amort_steps = tuple(self.amortization_schedule)
        if rtype == RedemptionType.AMORTISING or btype == BondType.AMORTISING:
            rtype = RedemptionType.AMORTISING
            if not amort_steps:
                raise ValueError(
                    "amortization_schedule is required when redemption_type is 'amortising'"
                )
            prev_d: date | None = None
            total_principal = 0.0
            for step in amort_steps:
                if not (issue < step.date <= maturity):
                    raise ValueError(
                        f"amortization date {step.date.isoformat()} must be in (issue_date, maturity_date]"
                    )
                if prev_d is not None and step.date <= prev_d:
                    raise ValueError("amortization_schedule dates must be strictly increasing")
                prev_d = step.date
                total_principal += step.amount
            if abs(total_principal - face) > 1e-6 * max(1.0, face):
                raise ValueError(
                    f"amortization_schedule principal sum ({total_principal}) must equal face_value ({face})"
                )
        elif amort_steps:
            raise ValueError(
                "amortization_schedule is only allowed when redemption_type is 'amortising'"
            )

        # Call schedule validation.
        calls = tuple(self.call_schedule)
        if btype == BondType.CALLABLE and not calls:
            raise ValueError("call_schedule is required when bond_type is 'callable'")
        prev_call: date | None = None
        for c in calls:
            if not (issue < c.call_date < maturity):
                raise ValueError(
                    f"call_date {c.call_date.isoformat()} must be strictly inside (issue_date, maturity_date)"
                )
            if prev_call is not None and c.call_date <= prev_call:
                raise ValueError("call_schedule dates must be strictly increasing")
            prev_call = c.call_date

        object.__setattr__(self, "bond_type", btype)
        object.__setattr__(self, "redemption_type", rtype)
        object.__setattr__(self, "day_count", dc)
        object.__setattr__(self, "business_day_rule", bdc)
        object.__setattr__(self, "stub_type", stub)
        object.__setattr__(self, "issue_date", issue)
        object.__setattr__(self, "maturity_date", maturity)
        object.__setattr__(self, "face_value", face)
        object.__setattr__(self, "coupon_rate", coupon)
        object.__setattr__(self, "frequency", freq)
        object.__setattr__(self, "settlement_lag", lag)
        object.__setattr__(self, "calendar", cal_obj.name)
        object.__setattr__(self, "custom_holidays", holidays)
        object.__setattr__(self, "end_of_month", eom)
        object.__setattr__(self, "accrual_adjusted", acc_adj)
        object.__setattr__(self, "first_coupon_date", first_cpn)
        object.__setattr__(self, "penultimate_coupon_date", penult_cpn)
        object.__setattr__(self, "floating_spread", spread)
        object.__setattr__(self, "compounding_frequency", comp_freq)
        object.__setattr__(self, "amortization_schedule", amort_steps)
        object.__setattr__(self, "call_schedule", calls)

    def get_calendar(self) -> Calendar:
        """Return the resolved Calendar object including any custom holidays."""
        return get_calendar(self.calendar, extra_holidays=self.custom_holidays)

    @property
    def effective_compounding_frequency(self) -> int:
        """Compounding frequency used for YTM calculations (defaults to 2 for zero-coupon)."""
        if self.compounding_frequency is not None:
            return self.compounding_frequency
        return self.frequency if self.frequency > 0 else 2

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BondTermSheet:
        """Validate and construct a BondTermSheet from a dictionary."""
        if not isinstance(raw, dict):
            raise ValueError(f"Term sheet must be a JSON object, got {type(raw).__name__}")

        unknown = set(raw.keys()) - _ALLOWED_FIELDS
        if unknown:
            raise ValueError(f"Unknown term sheet field(s): {sorted(unknown)}")

        required = {"issue_date", "maturity_date", "face_value", "frequency", "day_count"}
        missing = sorted(required - set(raw.keys()))
        if missing:
            raise ValueError(f"Missing required term sheet field(s): {missing}")

        if raw.get("frequency") != 0 and str(raw.get("bond_type", "fixed")).strip().lower() not in {
            "zero",
            "zero_coupon",
            "zero-coupon",
        } and "coupon_rate" not in raw:
            raise ValueError("Missing required term sheet field(s): ['coupon_rate']")

        data = dict(raw)
        if "amortization_schedule" in data:
            raw_amort = data["amortization_schedule"]
            if not isinstance(raw_amort, list):
                raise ValueError("amortization_schedule must be a list of {date, amount}")
            steps: list[AmortizationStep] = []
            for item in raw_amort:
                if not isinstance(item, dict) or set(item.keys()) != {"date", "amount"}:
                    raise ValueError("Each amortization step must have exactly keys {'date', 'amount'}")
                steps.append(
                    AmortizationStep(
                        date=_parse_iso_date(item["date"], "amortization_schedule[].date"),
                        amount=item["amount"],
                    )
                )
            data["amortization_schedule"] = tuple(steps)

        if "call_schedule" in data:
            raw_calls = data["call_schedule"]
            if not isinstance(raw_calls, list):
                raise ValueError("call_schedule must be a list of {call_date, call_price}")
            calls: list[CallOption] = []
            for item in raw_calls:
                if not isinstance(item, dict) or set(item.keys()) != {"call_date", "call_price"}:
                    raise ValueError("Each call option must have exactly keys {'call_date', 'call_price'}")
                calls.append(
                    CallOption(
                        call_date=_parse_iso_date(item["call_date"], "call_schedule[].call_date"),
                        call_price=item["call_price"],
                    )
                )
            data["call_schedule"] = tuple(calls)

        if "custom_holidays" in data:
            raw_hols = data["custom_holidays"]
            if not isinstance(raw_hols, list):
                raise ValueError("custom_holidays must be a list of YYYY-MM-DD strings")
            data["custom_holidays"] = tuple(
                _parse_iso_date(h, "custom_holidays[]") for h in raw_hols
            )

        return cls(**data)

    @classmethod
    def from_json(cls, text: str) -> BondTermSheet:
        """Parse and validate a JSON string into a BondTermSheet."""
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid term sheet JSON: {exc}") from exc
        return cls.from_dict(payload)

    @classmethod
    def from_file(cls, path: str | Path) -> BondTermSheet:
        """Load and validate a JSON file into a BondTermSheet."""
        content = Path(path).read_text(encoding="utf-8")
        return cls.from_json(content)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the term sheet to a JSON-compatible dictionary."""
        return {
            "bond_id": self.bond_id,
            "bond_type": self.bond_type.value,
            "face_value": self.face_value,
            "issue_date": self.issue_date.isoformat(),
            "maturity_date": self.maturity_date.isoformat(),
            "coupon_rate": self.coupon_rate,
            "frequency": self.frequency,
            "day_count": self.day_count.value,
            "business_day_rule": self.business_day_rule.value,
            "calendar": self.calendar,
            "custom_holidays": [d.isoformat() for d in self.custom_holidays],
            "settlement_lag": self.settlement_lag,
            "redemption_type": self.redemption_type.value,
            "amortization_schedule": [
                {"date": s.date.isoformat(), "amount": s.amount}
                for s in self.amortization_schedule
            ],
            "call_schedule": [
                {"call_date": c.call_date.isoformat(), "call_price": c.call_price}
                for c in self.call_schedule
            ],
            "stub_type": self.stub_type.value,
            "end_of_month": self.end_of_month,
            "accrual_adjusted": self.accrual_adjusted,
            "first_coupon_date": (
                self.first_coupon_date.isoformat() if self.first_coupon_date else None
            ),
            "penultimate_coupon_date": (
                self.penultimate_coupon_date.isoformat()
                if self.penultimate_coupon_date
                else None
            ),
            "floating_spread": self.floating_spread,
            "compounding_frequency": self.compounding_frequency,
        }

    def to_json(self) -> str:
        """Serialize deterministically to JSON."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)
