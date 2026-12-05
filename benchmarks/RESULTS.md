# Benchmark Results

## Environment
- **OS**: `Windows-11-10.0.26300-SP0`
- **CPU**: `Intel64 Family 6 Model 158 Stepping 10, GenuineIntel (8 logical cores)`
- **RAM**: `7.9 GB`
- **Python / NumPy**: `3.12.10` / `2.5.5`
- **Workload**: Deterministic synthetic portfolio (`seed=42`) of 4Y–30Y fixed-rate bonds across annual/semiannual/quarterly frequencies and `Actual/Actual ICMA`, `30/360 Bond Basis`, `Actual/365 Fixed`.

## Profiling Diagnosis (`cProfile`, 10k bonds)
- **Before**: `18,833,027` function calls in `11.383s` — `generate_schedule` (`5.953s` cumtime) and `build_cash_flows` / `year_fraction` (`3.404s` cumtime) dominated 82% of runtime.
- **Optimizations applied**:
  1. `@lru_cache` on `_generate_schedule_cached`, `_cached_period_year_fractions`, and `_cached_schedule_discount_times`.
  2. `price_yield_batch_vectorized`: groups bonds by `(Schedule, DayCount, comp_freq)` and evaluates 2D NumPy discount/cash-flow matrices via `np.einsum`.
- **After**: `1,970,537` function calls in `1.556s` under `cProfile` (`generate_schedule` dropped from `5.953s` to `0.133s`).

## Measured Before / After Numbers

| Mode | N | Total (s) | Throughput (bonds/s) | p50 (us) | p95 (us) | p99 (us) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline loop | 1,000 | 0.349 | 2,864.5 | 213.2 | 1,054.8 | 1,783.2 |
| Baseline loop | 10,000 | 3.332 | 3,001.6 | 207.4 | 1,027.5 | 1,392.6 |
| Baseline loop | 100,000 | 33.663 | 2,970.6 | 207.7 | 1,022.8 | 1,474.1 |
| Cached loop | 1,000 | 0.117 | 8,525.8 | 75.1 | 323.9 | 567.6 |
| Cached loop | 10,000 | 1.056 | 9,468.4 | 74.5 | 320.5 | 352.1 |
| Cached loop | 100,000 | 11.548 | 8,659.5 | 76.5 | 323.6 | 480.3 |
| Vectorized batch | 1,000 | 0.0202 | 49,444.2 | 20.22* | 41.82* | 44.62* |
| Vectorized batch | 10,000 | 0.1023 | 97,716.9 | 10.23* | 14.47* | 15.28* |
| Vectorized batch | 100,000 | 1.0179 | 98,241.9 | 10.18* | 10.27* | 10.29* |

*\*Amortized per-bond latency across 5 median-timed batch invocations.*
