# Problem 1 — High-Precision Bond Pricing Engine

- **Candidate Name**: `<CANDIDATE_NAME>`
- **College & Roll Number**: `<COLLEGE_NAME>` / `<ROLL_NUMBER>`
- **GitHub Link**: `https://github.com/121hemank/yubi-challenge-bond-engine.git`
- **Commit Hash**: `<FINAL_COMMIT_SHA_SENT_TO_COORDINATOR>` *(A commit cannot contain its own SHA; final SHA will be sent separately to the coordinator.)*

## 1. Problem Definition
Build a deterministic fixed-income valuation, risk, and demand-elasticity engine in Python 3.12 and NumPy, verified offline against QuantLib. The engine must strictly validate JSON term sheets and support five day counts, business-day calendars, stubbed schedules, par/zero curve bootstrapping, fixed, zero-coupon, amortising, floating, and callable bonds, analytic and key-rate risk, and log-log demand elasticity.

## 2. Solution Approach
An analyst provides a term sheet JSON (and optional market curve JSON) to price securities reproducibly:
1. Validate JSON strictly (`BondTermSheet.from_dict`), rejecting unknown fields, `NaN`/`inf`, and invalid schedules.
2. Resolve `settlement_date` via `T+N` business-day shifting (`Calendar.advance`).
3. Generate coupon periods backward from maturity (handling stubs and EOM) and build cash flows.
4. Compute clean/dirty price, accrued interest, YTM, Z-spread, and risk sensitivities.

**Trade-offs**: Using pure Python + NumPy in production instead of wrapping QuantLib keeps runtime dependencies minimal (only `numpy`) and every line readable, while reserving QuantLib for independent test parity. Callable bonds use deterministic price-to-worst rather than an option-adjusted tree to avoid volatility-surface assumptions.

## 3. User Interface Design (CLI)
The `bondengine` CLI exposes four deterministic subcommands with `--format json|text`:
- `price`: prices a term sheet from `--ytm`, `--clean-price`, `--dirty-price`, or `--curve` (+ `--z-spread`).
- `risk`: reports Macaulay/modified duration, convexity, DV01, and tent-shifted key rate durations.
- `batch`: prices JSON portfolios in input order with optional risk and file output.
- `demo`: runs end-to-end on synthetic `data/` files across all five bond types and demand elasticity.

## 4. System Architecture and Technical Approach
Modules under `src/bondengine/` follow a strict DAG: `rounding`, `daycount`, `calendars`, `schedule`, `termsheet`, `curve`, `pricing`, `risk`, `demand`, `cli`.
- **Pricing**: `dirty = sum(CF_k * (1 + y/f)^(-f * T_k))`, where `T_k` steps ICMA reference periods or anchors non-ICMA offsets to `accrual_start`; `clean = dirty - accrued`.
- **Curve**: Par bootstrapping solves terminal `DF(T_i)` via log-linear interpolation across multi-period gaps; extrapolation uses flat zero rate on `[0, t_1)` and flat forward rate beyond `t_n`.
- **Solvers**: YTM and Z-spread use safeguarded Newton-Raphson with analytic derivatives and bisection fallback on `(-f, +inf)`.
- **Risk**: Analytic duration, convexity, DV01, and tent-shifted key rate durations summing to effective duration.
- **Demand**: Log-log OLS `ln Q = ln A + e * ln P` with Student-t confidence intervals, distinct from yield duration.

## 5. Invariants, Concurrency and Edge Conditions
Tests enforce: price-yield-price round-trip `< 1e-10`; strict price monotonicity in yield; par on coupon date when `coupon == yield`; `dirty = clean + accrued`; amortising principal sum equals `face_value`; analytic risk matches finite differences; and QuantLib parity across 120+ generated bonds (`<= 1e-9` price/accrued, `<= 1e-8` YTM). Edge cases include leap days, EOM, coupon-date settlement, negative yields, stubs, holiday rolls, invalid JSON, and `SolverConvergenceError`. Frozen immutable structures (`BondTermSheet`, `Schedule`, `ZeroCurve`) make `lru_cache` lookups and concurrent reads thread-safe with zero wall-clock calls.

## 6. Empirical Benchmarks
Environment: `Windows-11-10.0.26300-SP0`, 8-core Intel64 CPU, 7.9 GB RAM, Python 3.12.10, NumPy 2.5.5; `seed=42` synthetic 4Y–30Y fixed bonds.
- **Baseline loop**: 1k `0.349s` (`2,864.5/s`, `p50=213.2us`), 10k `3.332s` (`3,001.6/s`, `p50=207.4us`), 100k `33.663s` (`2,970.6/s`, `p50=207.7us`, `p99=1,474.1us`).
- **`cProfile` (10k)**: `generate_schedule` (`5.953s`) and `build_cash_flows` (`3.404s`) took 82% of runtime.
- **Cached loop**: 1k `0.117s` (`8,525.8/s`, `p50=75.1us`), 10k `1.056s` (`9,468.4/s`, `p50=74.5us`), 100k `11.548s` (`8,659.5/s`, `p50=76.5us`, `p99=480.3us`).
- **Vectorized NumPy batch**: 1k `0.0202s` (`49,444.2/s`), 10k `0.1023s` (`97,716.9/s`), 100k `1.0179s` (`98,241.9/s`, `10.18us`/bond).

## 7. Trade-offs and Scalability Limits at 10x
At 10x scale (`1,000,000` bonds), vectorized discounting scales linearly (~10s single-process), while Python `BondTermSheet` object allocation and `lru_cache` eviction above 4,096 distinct schedules dominate. Scaling beyond 1M bonds requires columnar NumPy/Arrow inputs and multiprocessing across schedule groups.

## 8. AI Assistance Audit Log
- **Tools used**: Google Antigravity (not OpenCode) for phased implementation/testing; Claude for initial planning.
- **Real flaws caught** (from [AI_LOG.md](AI_LOG.md)):
  1. `US_GOVT` missed SIFMA's rule keeping markets open on Good Friday on the 1st Friday of April (`2021-04-02`) and Saturday New Year's/Veterans Day non-observance (`2021-12-31`, `2023-11-10`).
  2. Step-by-step `30/360` discounting drifted on `31`-day settlements and payment rolls; fixed by anchoring non-ICMA discounting to `accrual_start` minus accrued fraction.
