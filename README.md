# Bond Pricing Engine (`bondengine`)

A deterministic, high-precision fixed-income bond pricing, risk, and demand-elasticity engine built with Python 3.12 and NumPy (`QuantLib` used solely in tests as an independent reference).

## Repository Layout

- `src/bondengine/` — Core modules (`termsheet`, `calendars`, `daycount`, `schedule`, `curve`, `pricing`, `risk`, `demand`, `cli`, `rounding`).
- `tests/` — Unit, property-based (`hypothesis`), and `QuantLib` parity tests.
- `data/` — Synthetic sample term sheets and market data (added in later phases).
- `benchmarks/` — Throughput and latency benchmark scripts (added in Phase 7).
- `AI_LOG.md` — Real incidents, diagnoses, and fixes during development.
- `SUBMISSION.md` — Final technical submission write-up.

## Conventions & Determinism

- **Internal precision**: All calculations use IEEE-754 `float64`.
- **Centralized rounding policy** (`src/bondengine/rounding.py`): Rounding is applied only at formatted/serialized output boundaries:
  - Prices, accrued interest, and cash flows: **6 decimal places**
  - Yields, spreads, and durations/risk rates: **8 decimal places**
- **Day-count conventions** (`src/bondengine/daycount.py`):
  - `30/360 Bond Basis` (ISDA)
  - `30E/360` (Eurobond)
  - `Actual/360`
  - `Actual/365 Fixed`
  - `Actual/Actual ICMA` (requires explicit `ref_start`, `ref_end`, and `frequency`)

## Local Setup & Tests

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.lock
pip install --no-deps -e .
pytest -v
```

## Docker & Make

On Linux/macOS with Docker and `make`:

```bash
make run
```

Or using plain Docker commands:

```bash
docker build -t bondengine:latest .
docker run --rm bondengine:latest pytest -v
```

*(Note: CI in `.github/workflows/ci.yml` runs both native `pytest` and the Docker build + test container on `ubuntu-latest`.)*
