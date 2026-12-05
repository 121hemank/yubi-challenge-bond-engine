"""Command-line interface for bond pricing, risk, batch runs, and demo."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from bondengine.curve import ZeroCurve
from bondengine.demand import fit_demand_model, load_demand_data
from bondengine.pricing import (
    price_batch,
    price_bond,
    price_from_curve,
    z_spread,
)
from bondengine.risk import compute_risk_metrics, key_rate_durations
from bondengine.rounding import format_price, format_rate, round_price, round_rate
from bondengine.termsheet import BondTermSheet, BondType


def _parse_optional_date(raw: str | None) -> date | None:
    if raw is None:
        return None
    return date.fromisoformat(raw.strip())


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


def _run_price(args: argparse.Namespace) -> int:
    terms = BondTermSheet.from_file(args.term_sheet)
    curve = ZeroCurve.from_file(args.curve) if args.curve else None
    val_date = _parse_optional_date(args.valuation_date)
    settle_date = _parse_optional_date(args.settlement_date)
    if val_date is None and settle_date is None and curve is not None:
        val_date = curve.valuation_date

    computed_z: float | None = None
    if args.ytm is not None:
        res = price_bond(
            terms,
            ytm=args.ytm,
            valuation_date=val_date,
            settlement_date=settle_date,
        )
        if curve is not None:
            computed_z = z_spread(
                terms,
                curve,
                dirty_price=res.dirty_price,
                settlement_date=res.settlement_date,
                compounding=args.spread_compounding,
                fixing_rate=args.fixing_rate,
            )
    elif args.clean_price is not None or args.dirty_price is not None:
        if terms.bond_type == BondType.FLOATING:
            if curve is None:
                raise ValueError("Floating-rate bonds require --curve")
            computed_z = z_spread(
                terms,
                curve,
                clean_price=args.clean_price,
                dirty_price=args.dirty_price,
                valuation_date=val_date,
                settlement_date=settle_date,
                compounding=args.spread_compounding,
                fixing_rate=args.fixing_rate,
            )
            res = price_from_curve(
                terms,
                curve,
                z_spread_value=computed_z,
                spread_compounding=args.spread_compounding,
                valuation_date=val_date,
                settlement_date=settle_date,
                fixing_rate=args.fixing_rate,
            )
        else:
            res = price_bond(
                terms,
                clean_price=args.clean_price,
                dirty_price=args.dirty_price,
                valuation_date=val_date,
                settlement_date=settle_date,
            )
            if curve is not None:
                computed_z = z_spread(
                    terms,
                    curve,
                    dirty_price=res.dirty_price,
                    settlement_date=res.settlement_date,
                    compounding=args.spread_compounding,
                )
    elif curve is not None:
        res = price_from_curve(
            terms,
            curve,
            z_spread_value=args.z_spread,
            spread_compounding=args.spread_compounding,
            valuation_date=val_date,
            settlement_date=settle_date,
            fixing_rate=args.fixing_rate,
        )
        computed_z = args.z_spread
    else:
        raise ValueError("Provide one of --ytm, --clean-price, --dirty-price, or --curve")

    out = res.to_dict(rounded=True)
    out["bond_type"] = terms.bond_type.value
    if computed_z is not None:
        out["z_spread"] = round_rate(computed_z)
    if args.no_cash_flows:
        out.pop("cash_flows", None)

    if args.format == "json":
        print(_dump_json(out))
    else:
        print(f"Bond:        {out['bond_id']} ({out['bond_type']})")
        print(f"Settlement:  {out['settlement_date']}")
        print(f"Clean Price: {format_price(res.clean_price)}")
        print(f"Dirty Price: {format_price(res.dirty_price)}")
        print(f"Accrued:     {format_price(res.accrued_interest)}")
        print(f"YTM:         {format_rate(res.ytm)}")
        if computed_z is not None:
            print(f"Z-Spread:    {format_rate(computed_z)}")
        if "workout_date" in out:
            print(f"Workout:     {out['workout_date']} ({out['workout_type']}; {out['pricing_note']})")
    return 0


def _run_risk(args: argparse.Namespace) -> int:
    terms = BondTermSheet.from_file(args.term_sheet)
    curve = ZeroCurve.from_file(args.curve) if args.curve else None
    val_date = _parse_optional_date(args.valuation_date)
    settle_date = _parse_optional_date(args.settlement_date)
    if val_date is None and settle_date is None and curve is not None:
        val_date = curve.valuation_date

    if args.ytm is not None:
        priced = price_bond(
            terms,
            ytm=args.ytm,
            valuation_date=val_date,
            settlement_date=settle_date,
        )
    elif args.clean_price is not None or args.dirty_price is not None:
        if terms.bond_type == BondType.FLOATING:
            if curve is None:
                raise ValueError("Floating-rate bonds require --curve")
            z = z_spread(
                terms,
                curve,
                clean_price=args.clean_price,
                dirty_price=args.dirty_price,
                valuation_date=val_date,
                settlement_date=settle_date,
                fixing_rate=args.fixing_rate,
            )
            priced = price_from_curve(
                terms,
                curve,
                z_spread_value=z,
                valuation_date=val_date,
                settlement_date=settle_date,
                fixing_rate=args.fixing_rate,
            )
        else:
            priced = price_bond(
                terms,
                clean_price=args.clean_price,
                dirty_price=args.dirty_price,
                valuation_date=val_date,
                settlement_date=settle_date,
            )
    elif curve is not None:
        priced = price_from_curve(
            terms,
            curve,
            z_spread_value=args.z_spread,
            valuation_date=val_date,
            settlement_date=settle_date,
            fixing_rate=args.fixing_rate,
        )
    else:
        raise ValueError("Provide one of --ytm, --clean-price, --dirty-price, or --curve")

    out: dict[str, Any] = {}
    if terms.bond_type != BondType.FLOATING:
        metrics = compute_risk_metrics(
            terms,
            priced.ytm,
            settlement_date=priced.settlement_date,
        )
        out = metrics.to_dict(rounded=True)
    else:
        out = {
            "bond_id": terms.bond_id,
            "settlement_date": priced.settlement_date.isoformat(),
            "clean_price": round_price(priced.clean_price),
            "dirty_price": round_price(priced.dirty_price),
            "accrued_interest": round_price(priced.accrued_interest),
            "ytm": round_rate(priced.ytm),
        }

    if curve is not None:
        tenors = tuple(float(x.strip()) for x in args.key_tenors.split(",") if x.strip())
        krd = key_rate_durations(
            terms,
            curve,
            key_tenors=tenors,
            z_spread_value=args.z_spread,
            settlement_date=priced.settlement_date,
            fixing_rate=args.fixing_rate,
        )
        krd_dict = krd.to_dict(rounded=True)
        out["effective_duration"] = krd_dict["effective_duration"]
        out["effective_convexity"] = krd_dict["effective_convexity"]
        out["key_rate_durations"] = krd_dict["key_rate_durations"]
        out["key_rate_dv01s"] = krd_dict["key_rate_dv01s"]

    if args.format == "json":
        print(_dump_json(out))
    else:
        print(f"Bond:              {out['bond_id']} ({terms.bond_type.value})")
        print(f"Settlement:        {out['settlement_date']}")
        print(f"Dirty Price:       {format_price(priced.dirty_price)}")
        print(f"YTM:               {format_rate(priced.ytm)}")
        if "macaulay_duration" in out:
            print(f"Macaulay Duration: {out['macaulay_duration']:.8f}")
            print(f"Modified Duration: {out['modified_duration']:.8f}")
            print(f"Convexity:         {out['convexity']:.8f}")
            print(f"DV01:              {out['dv01']:.6f}")
        if "effective_duration" in out:
            print(f"Effective Dur:     {out['effective_duration']:.8f}")
            print(f"Effective Conv:    {out['effective_convexity']:.8f}")
    return 0


def _run_batch(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        items = payload
        default_curve = None
        default_val = None
    elif isinstance(payload, dict) and "bonds" in payload:
        items = payload["bonds"]
        default_curve = (
            ZeroCurve.from_dict(payload["curve"]) if payload.get("curve") is not None else None
        )
        default_val = _parse_optional_date(payload.get("valuation_date"))
    else:
        raise ValueError("Batch JSON must be a list of items or an object with a 'bonds' list")

    if args.curve:
        default_curve = ZeroCurve.from_file(args.curve)
    if args.valuation_date:
        default_val = _parse_optional_date(args.valuation_date)
    if default_val is None and default_curve is not None:
        default_val = default_curve.valuation_date

    rows = price_batch(
        items,
        default_curve=default_curve,
        default_valuation_date=default_val,
        include_cash_flows=args.include_cash_flows,
    )

    if args.include_risk:
        for item, row in zip(items, rows):
            raw_ts = item.get("term_sheet", item)
            terms = BondTermSheet.from_dict(raw_ts)
            if terms.bond_type != BondType.FLOATING:
                rm = compute_risk_metrics(
                    terms,
                    float(row["ytm"]),
                    settlement_date=date.fromisoformat(row["settlement_date"]),
                ).to_dict(rounded=True)
                row["macaulay_duration"] = rm["macaulay_duration"]
                row["modified_duration"] = rm["modified_duration"]
                row["convexity"] = rm["convexity"]
                row["dv01"] = rm["dv01"]
            elif default_curve is not None:
                krd = key_rate_durations(
                    terms,
                    default_curve,
                    settlement_date=date.fromisoformat(row["settlement_date"]),
                    fixing_rate=item.get("fixing_rate"),
                )
                row["effective_duration"] = round_rate(krd.effective_duration)
                row["effective_convexity"] = round_rate(krd.effective_convexity)

    output_obj = {"count": len(rows), "results": rows}
    rendered = _dump_json(output_obj)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")

    if args.format == "json":
        print(rendered)
    else:
        print(f"Batch priced {len(rows)} bond(s):")
        for row in rows:
            print(
                f"  {row['bond_id']:18s} [{row['bond_type']:10s}] "
                f"clean={row['clean_price']:10.6f} dirty={row['dirty_price']:10.6f} "
                f"ytm={row['ytm']:.8f}"
            )
    return 0


def _run_demo(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    curve = ZeroCurve.from_file(data_dir / "sample_curve.json")
    bonds_payload = json.loads((data_dir / "sample_bonds.json").read_text(encoding="utf-8"))
    items = bonds_payload["bonds"] if isinstance(bonds_payload, dict) else bonds_payload
    val_date = (
        date.fromisoformat(bonds_payload["valuation_date"])
        if isinstance(bonds_payload, dict) and bonds_payload.get("valuation_date")
        else curve.valuation_date
    )

    priced_rows = price_batch(
        items,
        default_curve=curve,
        default_valuation_date=val_date,
        include_cash_flows=False,
    )
    for item, row in zip(items, priced_rows):
        terms = BondTermSheet.from_dict(item.get("term_sheet", item))
        settle = date.fromisoformat(row["settlement_date"])
        if terms.bond_type != BondType.FLOATING:
            rm = compute_risk_metrics(terms, float(row["ytm"]), settlement_date=settle)
            row["modified_duration"] = round_rate(rm.modified_duration)
            row["convexity"] = round_rate(rm.convexity)
            row["dv01"] = round_price(rm.dv01)
        else:
            krd = key_rate_durations(
                terms,
                curve,
                settlement_date=settle,
                fixing_rate=item.get("fixing_rate"),
            )
            row["effective_duration"] = round_rate(krd.effective_duration)

    prices_d, quantities_d = load_demand_data(data_dir / "sample_demand.json")
    demand_model = fit_demand_model(prices_d, quantities_d, confidence_level=0.95)
    demand_dict = demand_model.to_dict(rounded=True)
    demand_dict["estimated_quantity_at_100"] = round_price(demand_model.estimate_demand(100.0))

    summary = {
        "synthetic_data": True,
        "valuation_date": val_date.isoformat(),
        "curve_pillars": len(curve.times),
        "bonds": priced_rows,
        "demand_elasticity": demand_dict,
    }

    if args.format == "json":
        print(_dump_json(summary))
    else:
        print(f"=== Bond Engine Demo (Synthetic Data as of {val_date.isoformat()}) ===")
        print(f"Bootstrapped par curve with {len(curve.times)} pillars.\n")
        for row in priced_rows:
            dur_str = (
                f"mod_dur={row['modified_duration']:.6f} dv01={row['dv01']:.6f}"
                if "modified_duration" in row
                else f"eff_dur={row['effective_duration']:.6f}"
            )
            extra = f" ({row['pricing_note']})" if "pricing_note" in row else ""
            print(
                f"  {row['bond_id']:18s} | {row['bond_type']:10s} | "
                f"clean={row['clean_price']:10.6f} | dirty={row['dirty_price']:10.6f} | "
                f"accrued={row['accrued_interest']:8.6f} | ytm={row['ytm']:.8f} | {dur_str}{extra}"
            )
        print("\n=== Price Elasticity of Demand (Log-Log OLS, Distinct from Duration) ===")
        print(
            f"  Model: Q = {demand_dict['scale_a']:.6f} * P^({demand_dict['elasticity']:.8f})"
        )
        print(
            f"  95% CI for e: [{demand_dict['ci_low']:.8f}, {demand_dict['ci_high']:.8f}], "
            f"R^2={demand_dict['r_squared']:.8f}"
        )
        print(f"  Estimated demand at P=100.000000: {demand_dict['estimated_quantity_at_100']:.6f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bondengine",
        description="High-precision deterministic bond pricing, risk, and demand CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # price
    p_price = sub.add_parser("price", help="Price a single bond term sheet.")
    p_price.add_argument("--term-sheet", required=True, help="Path to bond term sheet JSON.")
    p_price.add_argument("--ytm", type=float, default=None, help="Periodic YTM in decimal.")
    p_price.add_argument("--clean-price", type=float, default=None, help="Clean price.")
    p_price.add_argument("--dirty-price", type=float, default=None, help="Dirty price.")
    p_price.add_argument("--curve", default=None, help="Path to ZeroCurve JSON.")
    p_price.add_argument("--z-spread", type=float, default=0.0, help="Z-spread in decimal.")
    p_price.add_argument(
        "--spread-compounding",
        type=int,
        default=0,
        choices=[0, 1, 2, 4, 12],
        help="Z-spread compounding (0=continuous, 1/2/4/12=periodic).",
    )
    p_price.add_argument("--fixing-rate", type=float, default=None, help="Current reset index rate for FRN.")
    p_price.add_argument("--valuation-date", default=None, help="Valuation date (YYYY-MM-DD).")
    p_price.add_argument("--settlement-date", default=None, help="Settlement date (YYYY-MM-DD).")
    p_price.add_argument("--no-cash-flows", action="store_true", help="Omit cash-flow table.")
    p_price.add_argument("--format", choices=["json", "text"], default="json")
    p_price.set_defaults(func=_run_price)

    # risk
    p_risk = sub.add_parser("risk", help="Compute duration, convexity, DV01, and KRDs.")
    p_risk.add_argument("--term-sheet", required=True, help="Path to bond term sheet JSON.")
    p_risk.add_argument("--ytm", type=float, default=None, help="Periodic YTM in decimal.")
    p_risk.add_argument("--clean-price", type=float, default=None, help="Clean price.")
    p_risk.add_argument("--dirty-price", type=float, default=None, help="Dirty price.")
    p_risk.add_argument("--curve", default=None, help="Path to ZeroCurve JSON for KRDs.")
    p_risk.add_argument("--z-spread", type=float, default=0.0, help="Z-spread in decimal.")
    p_risk.add_argument("--fixing-rate", type=float, default=None, help="Current reset index rate for FRN.")
    p_risk.add_argument("--valuation-date", default=None, help="Valuation date (YYYY-MM-DD).")
    p_risk.add_argument("--settlement-date", default=None, help="Settlement date (YYYY-MM-DD).")
    p_risk.add_argument(
        "--key-tenors",
        default="0.5,1,2,3,5,7,10,20,30",
        help="Comma-separated key tenors in years for KRD.",
    )
    p_risk.add_argument("--format", choices=["json", "text"], default="json")
    p_risk.set_defaults(func=_run_risk)

    # batch
    p_batch = sub.add_parser("batch", help="Price a batch portfolio from JSON.")
    p_batch.add_argument("--input", required=True, help="Path to batch JSON file.")
    p_batch.add_argument("--curve", default=None, help="Optional default curve JSON.")
    p_batch.add_argument("--valuation-date", default=None, help="Default valuation date (YYYY-MM-DD).")
    p_batch.add_argument("--include-risk", action="store_true", help="Include duration/convexity/DV01.")
    p_batch.add_argument("--include-cash-flows", action="store_true", help="Include cash-flow schedules.")
    p_batch.add_argument("--output", default=None, help="Optional output JSON file path.")
    p_batch.add_argument("--format", choices=["json", "text"], default="json")
    p_batch.set_defaults(func=_run_batch)

    # demo
    p_demo = sub.add_parser("demo", help="Run deterministic demo on synthetic sample data/.")
    p_demo.add_argument("--data-dir", default="data", help="Directory containing sample JSON files.")
    p_demo.add_argument("--format", choices=["json", "text"], default="text")
    p_demo.set_defaults(func=_run_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the bondengine CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
