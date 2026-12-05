# Bond Pricing Engine (`bondengine`)

A deterministic, high-precision fixed-income bond pricing, risk, and demand-elasticity engine built in Python 3.12 and NumPy (`QuantLib` is used solely in tests as an independent reference).

## Features

- **Strict Term Sheet Validation** (`src/bondengine/termsheet.py`): Schema-checked JSON loading rejecting unknown fields, `NaN`/`inf`, booleans passed as numbers, invalid dates, mismatched zero-coupon fields, and invalid amortisation/call schedules.
- **Day Counts** (`src/bondengine/daycount.py`): `30/360 Bond Basis` (ISDA), `30E/360`, `Actual/360`, `Actual/365 Fixed`, and `Actual/Actual ICMA` (requires `ref_start`, `ref_end`, and `frequency`).
- **Calendars & Schedules** (`src/bondengine/calendars.py`, `src/bondengine/schedule.py`): `Following`, `Modified Following`, `Preceding`, `Unadjusted`; built-in `NONE`, `WEEKENDS`, `TARGET`, `US_GOVT`, `INDIA` (fixed holidays + `custom_holidays`); backward/forward schedule generation, short/long front & back stubs, EOM rule, and `T+N` settlement lag.
- **Curve & Spreads** (`src/bondengine/curve.py`, `src/bondengine/pricing.py`): Par & zero bootstrapping (consistent log-linear solve across multi-period gaps), log-linear discount-factor interpolation, flat-zero short / flat-forward long extrapolation, and continuous or periodic Z-spread.
- **Instruments**: Fixed, zero-coupon, amortising, floating-rate notes (forward projection), and callable bonds (priced to worst; **not option-adjusted**).
- **Risk** (`src/bondengine/risk.py`): Analytic Macaulay/modified duration, convexity, DV01, central finite-difference checks, and tent-shifted key rate durations.
- **Demand Elasticity** (`src/bondengine/demand.py`): Log-log OLS ($Q = A \cdot P^e$) with Student-$t$ confidence intervals and demand prediction (documented as distinct from yield duration).
- **CLI & Batch** (`src/bondengine/cli.py`): `bondengine price`, `bondengine risk`, `bondengine batch`, `bondengine demo`, plus `price_yield_batch_vectorized`.

## Conventions & Determinism

- Internal arithmetic uses IEEE-754 `float64` with zero wall-clock time or unseeded randomness.
- Centralized rounding (`src/bondengine/rounding.py`) applies only at output formatting/JSON boundaries: **6 decimal places** for prices/accrued/cash flows/DV01, **8 decimal places** for yields/spreads/durations.

## Quickstart (Local)

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.lock
pip install --no-deps -e .

pytest -v
bondengine demo --data-dir data
```

### CLI Examples

```bash
bondengine price --term-sheet data/sample_bond_fixed.json --curve data/sample_curve.json --z-spread 0.0045 --format text
bondengine risk  --term-sheet data/sample_bond_fixed.json --curve data/sample_curve.json --format json
bondengine batch --input data/sample_bonds.json --curve data/sample_curve.json --include-risk
bondengine demo  --data-dir data
```

## Docker & Make

```bash
make run
```

Or using plain Docker commands:

```bash
docker build -t bondengine:latest .
docker run --rm bondengine:latest sh -c "pytest -q && bondengine demo --data-dir data"
```

*(Note: Docker and `make` were not available on PATH in the Windows development environment; `.github/workflows/ci.yml` builds and runs the Docker container on `ubuntu-latest`.)*

## Benchmarks

See [benchmarks/RESULTS.md](benchmarks/RESULTS.md) and [benchmarks/benchmark_pricing.py](benchmarks/benchmark_pricing.py). On `Windows-11-10.0.26300-SP0` (Intel64 8 logical cores, 7.9 GB RAM, Python 3.12.10, NumPy 2.5.5), schedule/time caching + 2D NumPy batch vectorization improved 100k fixed-bond pricing from `33.663s` (`2,970.6 bonds/s`) to `11.548s` (`8,659.5 bonds/s` per-bond loop) and `1.0179s` (`98,241.9 bonds/s`, `10.18 us` amortized) vectorized.
