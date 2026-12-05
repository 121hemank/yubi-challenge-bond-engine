"""End-to-end CLI and batch determinism tests."""

from __future__ import annotations

import json
from pathlib import Path

from bondengine.cli import main


def test_cli_price_and_risk_on_sample_data(capsys) -> None:
    rc = main(
        [
            "price",
            "--term-sheet",
            "data/sample_bond_fixed.json",
            "--curve",
            "data/sample_curve.json",
            "--z-spread",
            "0.0045",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["bond_id"] == "SYNTH-FIXED-5Y"
    assert out["z_spread"] == 0.0045
    assert out["dirty_price"] == pytest_approx(out["clean_price"] + out["accrued_interest"], 1e-5)
    assert len(out["cash_flows"]) > 0

    rc2 = main(
        [
            "risk",
            "--term-sheet",
            "data/sample_bond_fixed.json",
            "--curve",
            "data/sample_curve.json",
            "--format",
            "json",
        ]
    )
    assert rc2 == 0
    r_out = json.loads(capsys.readouterr().out)
    assert r_out["modified_duration"] > 0.0
    assert r_out["convexity"] > 0.0
    assert "key_rate_durations" in r_out


def pytest_approx(val: float, tol: float) -> object:
    import pytest

    return pytest.approx(val, abs=tol)


def test_cli_batch_and_demo_determinism(capsys, tmp_path: Path) -> None:
    out_file = tmp_path / "batch_out.json"
    rc = main(
        [
            "batch",
            "--input",
            "data/sample_bonds.json",
            "--curve",
            "data/sample_curve.json",
            "--include-risk",
            "--output",
            str(out_file),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    stdout1 = capsys.readouterr().out
    payload = json.loads(stdout1)
    assert payload["count"] == 5
    assert out_file.read_text(encoding="utf-8").strip() == stdout1.strip()

    # Byte-identical deterministic demo JSON across repeated invocations
    assert main(["demo", "--data-dir", "data", "--format", "json"]) == 0
    demo1 = capsys.readouterr().out
    assert main(["demo", "--data-dir", "data", "--format", "json"]) == 0
    demo2 = capsys.readouterr().out
    assert demo1 == demo2

    demo_obj = json.loads(demo1)
    assert demo_obj["synthetic_data"] is True
    assert len(demo_obj["bonds"]) == 5
    assert "elasticity" in demo_obj["demand_elasticity"]

    # Text demo mode succeeds cleanly
    assert main(["demo", "--data-dir", "data", "--format", "text"]) == 0
    text_out = capsys.readouterr().out
    assert "Bond Engine Demo" in text_out
    assert "Price Elasticity of Demand" in text_out


def test_cli_error_returns_nonzero(capsys) -> None:
    rc = main(["price", "--term-sheet", "data/nonexistent.json", "--ytm", "0.05"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Error:" in err


def test_cli_text_outputs_and_clean_price_mode(capsys) -> None:
    assert (
        main(
            [
                "price",
                "--term-sheet",
                "data/sample_bond_fixed.json",
                "--ytm",
                "0.05",
                "--valuation-date",
                "2025-01-15",
                "--format",
                "text",
            ]
        )
        == 0
    )
    txt = capsys.readouterr().out
    assert "Clean Price:" in txt
    assert "YTM:" in txt

    assert (
        main(
            [
                "price",
                "--term-sheet",
                "data/sample_bond_fixed.json",
                "--clean-price",
                "100.0",
                "--settlement-date",
                "2025-01-15",
                "--format",
                "json",
            ]
        )
        == 0
    )
    cp_out = json.loads(capsys.readouterr().out)
    assert cp_out["clean_price"] == pytest_approx(100.0, 1e-6)

    assert (
        main(
            [
                "risk",
                "--term-sheet",
                "data/sample_bond_fixed.json",
                "--ytm",
                "0.05",
                "--settlement-date",
                "2025-01-15",
                "--format",
                "text",
            ]
        )
        == 0
    )
    r_txt = capsys.readouterr().out
    assert "Macaulay Duration:" in r_txt
    assert "DV01:" in r_txt
