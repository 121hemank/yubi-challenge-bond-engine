"""Tests for log-log price elasticity of demand estimation."""

from __future__ import annotations

import numpy as np
import pytest

from bondengine.demand import (
    _student_t_ppf,
    fit_demand_model,
    generate_synthetic_demand_data,
    load_demand_data,
)


def test_student_t_critical_values() -> None:
    assert _student_t_ppf(0.975, 1) == pytest.approx(12.706204736, abs=1e-8)
    assert _student_t_ppf(0.975, 5) == pytest.approx(2.570581836, abs=1e-8)
    assert _student_t_ppf(0.975, 10) == pytest.approx(2.228138852, abs=1e-8)
    assert _student_t_ppf(0.975, 30) == pytest.approx(2.042272456, abs=1e-8)


def test_exact_noiseless_log_log_fit() -> None:
    prices = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    true_a = 5000.0
    true_e = -1.4
    quantities = true_a * np.power(prices, true_e)

    model = fit_demand_model(prices, quantities, confidence_level=0.95)
    assert model.scale_a == pytest.approx(true_a, rel=1e-12)
    assert model.elasticity == pytest.approx(true_e, abs=1e-12)
    assert model.std_error == pytest.approx(0.0, abs=1e-12)
    assert model.ci_low == pytest.approx(true_e, abs=1e-12)
    assert model.ci_high == pytest.approx(true_e, abs=1e-12)
    assert model.r_squared == pytest.approx(1.0, abs=1e-12)
    assert model.estimate_demand(100.0) == pytest.approx(true_a * (100.0 ** true_e), rel=1e-12)

    out = model.to_dict()
    assert "duration" in out["note"].lower()


def test_synthetic_noisy_demand_fit_and_sample_file() -> None:
    prices = np.linspace(85.0, 115.0, 20)
    p, q = generate_synthetic_demand_data(10000.0, -1.5, prices, log_noise_std=0.015, seed=7)
    model = fit_demand_model(p, q, confidence_level=0.95)
    assert model.ci_low < -1.5 < model.ci_high
    assert model.ci_low < model.elasticity < model.ci_high
    assert model.r_squared > 0.95

    sp, sq = load_demand_data("data/sample_demand.json")
    s_model = fit_demand_model(sp, sq)
    assert -2.0 < s_model.elasticity < -1.0
    assert s_model.estimate_demand(100.0) > 0.0


def test_demand_validation_errors() -> None:
    with pytest.raises(ValueError, match="At least 3"):
        fit_demand_model([100.0, 101.0], [10.0, 9.5])
    with pytest.raises(ValueError, match="strictly positive"):
        fit_demand_model([100.0, 0.0, 102.0], [10.0, 9.5, 9.0])
    with pytest.raises(ValueError, match="must vary"):
        fit_demand_model([100.0, 100.0, 100.0], [10.0, 9.5, 9.0])
    with pytest.raises(ValueError, match="confidence_level"):
        fit_demand_model([95.0, 100.0, 105.0], [11.0, 10.0, 9.0], confidence_level=1.2)
    model = fit_demand_model([95.0, 100.0, 105.0], [11.0, 10.0, 9.0])
    with pytest.raises(ValueError, match="strictly positive"):
        model.estimate_demand(-5.0)
