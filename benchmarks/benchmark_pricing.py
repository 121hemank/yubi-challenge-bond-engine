"""Benchmark and profile bond pricing throughput & latency at 1k, 10k, 100k bonds."""

from __future__ import annotations

import cProfile
import io
import os
import platform
import pstats
import sys
import time
from datetime import date

import numpy as np

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCount
from bondengine.pricing import price_from_yield, price_yield_batch_vectorized
from bondengine.termsheet import BondTermSheet


def _ram_gb() -> str:
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return f"{stat.ullTotalPhys / (1024**3):.1f} GB"
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return f"{kb / (1024**2):.1f} GB"
    except Exception:
        pass
    return "unknown"


def _machine_specs() -> str:
    lines = [
        f"OS:       {platform.platform()}",
        f"CPU:      {platform.processor() or platform.machine()} ({os.cpu_count()} logical cores)",
        f"RAM:      {_ram_gb()}",
        f"Python:   {sys.version.split()[0]}",
        f"NumPy:    {np.__version__}",
    ]
    return "\n".join(lines)


def build_synthetic_portfolio(n: int, seed: int = 42) -> tuple[list[BondTermSheet], np.ndarray, date]:
    """Generate `n` deterministic synthetic fixed-rate bonds for benchmarking."""
    rng = np.random.default_rng(seed)
    val_date = date(2025, 1, 15)
    issue_dates = [date(2022, 1, 15), date(2023, 1, 15), date(2024, 1, 15), date(2024, 7, 15)]
    tenors = [4, 5, 7, 10, 20, 30]
    freqs = [1, 2, 4]
    dcs = [DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_BOND, DayCount.ACT_365_FIXED]

    # Sample from a realistic desk universe of template structures + per-bond coupons/yields.
    terms_list: list[BondTermSheet] = []
    yields = rng.uniform(0.03, 0.075, size=n)
    coupons = rng.uniform(0.025, 0.07, size=n)
    issue_idx = rng.integers(0, len(issue_dates), size=n)
    tenor_idx = rng.integers(0, len(tenors), size=n)
    freq_idx = rng.integers(0, len(freqs), size=n)
    dc_idx = rng.integers(0, len(dcs), size=n)

    for i in range(n):
        iss = issue_dates[int(issue_idx[i])]
        mat = date(iss.year + tenors[int(tenor_idx[i])], iss.month, iss.day)
        terms_list.append(
            BondTermSheet(
                bond_id=f"BENCH-{i}",
                issue_date=iss,
                maturity_date=mat,
                face_value=100.0,
                coupon_rate=float(round(coupons[i], 4)),
                frequency=freqs[int(freq_idx[i])],
                day_count=dcs[int(dc_idx[i])],
                business_day_rule=BusinessDayConvention.MODIFIED_FOLLOWING,
                calendar="WEEKENDS",
                settlement_lag=2,
            )
        )
    return terms_list, yields, val_date


def _measure_single_loop(
    terms_list: list[BondTermSheet], yields: np.ndarray, settle: date
) -> dict[str, float]:
    n = len(terms_list)
    latencies_us = np.empty(n, dtype=np.float64)

    t_start = time.perf_counter()
    for i in range(n):
        t0 = time.perf_counter()
        _ = price_from_yield(terms_list[i], float(yields[i]), settlement_date=settle)
        latencies_us[i] = (time.perf_counter() - t0) * 1e6
    total_sec = time.perf_counter() - t_start

    return {
        "n": n,
        "total_sec": total_sec,
        "bonds_per_sec": n / total_sec,
        "p50_us": float(np.percentile(latencies_us, 50)),
        "p95_us": float(np.percentile(latencies_us, 95)),
        "p99_us": float(np.percentile(latencies_us, 99)),
    }


def _profile_10k(terms_list: list[BondTermSheet], yields: np.ndarray, settle: date) -> str:
    pr = cProfile.Profile()
    pr.enable()
    for i in range(len(terms_list)):
        _ = price_from_yield(terms_list[i], float(yields[i]), settlement_date=settle)
    pr.disable()
    buf = io.StringIO()
    ps = pstats.Stats(pr, stream=buf).sort_stats("tottime")
    ps.print_stats(12)
    return buf.getvalue()


def _measure_vectorized_batch(
    terms_list: list[BondTermSheet], yields: np.ndarray, settle: date, repeats: int = 5
) -> dict[str, float]:
    n = len(terms_list)
    # Warm-up 1 call for schedule/time cache vs steady-state batch timing
    batch_times_ms = np.empty(repeats, dtype=np.float64)
    for r in range(repeats):
        t0 = time.perf_counter()
        _ = price_yield_batch_vectorized(terms_list, yields, settlement_date=settle)
        batch_times_ms[r] = (time.perf_counter() - t0) * 1e3

    total_sec = float(np.median(batch_times_ms)) / 1e3
    per_bond_us = (total_sec / n) * 1e6
    return {
        "n": n,
        "total_sec": total_sec,
        "bonds_per_sec": n / total_sec,
        "p50_us": per_bond_us,
        "p95_us": float(np.percentile(batch_times_ms, 95) * 1e3 / n),
        "p99_us": float(np.percentile(batch_times_ms, 99) * 1e3 / n),
    }


def main() -> None:
    print("=== Machine Specifications ===")
    print(_machine_specs())
    print("\nGenerating synthetic 100k portfolio...")
    t_gen = time.perf_counter()
    portfolio_100k, yields_100k, settle = build_synthetic_portfolio(100_000, seed=42)
    print(f"Generated 100k termsheets in {time.perf_counter() - t_gen:.2f}s")

    print("\n=== cProfile (10k bonds, per-bond price_from_yield) ===")
    print(_profile_10k(portfolio_100k[:10_000], yields_100k[:10_000], settle))

    print("=== Per-Bond Loop Benchmarks (with schedule & time caching) ===")
    for n in (1_000, 10_000, 100_000):
        stats = _measure_single_loop(portfolio_100k[:n], yields_100k[:n], settle)
        print(
            f"  N={stats['n']:7d} | total={stats['total_sec']:6.3f}s | "
            f"throughput={stats['bonds_per_sec']:9.1f} bonds/s | "
            f"p50={stats['p50_us']:7.1f}us | p95={stats['p95_us']:7.1f}us | p99={stats['p99_us']:7.1f}us"
        )

    print("\n=== Vectorized Batch Benchmarks (price_yield_batch_vectorized) ===")
    for n in (1_000, 10_000, 100_000):
        stats = _measure_vectorized_batch(portfolio_100k[:n], yields_100k[:n], settle)
        print(
            f"  N={stats['n']:7d} | median_batch={stats['total_sec']:6.4f}s | "
            f"throughput={stats['bonds_per_sec']:10.1f} bonds/s | "
            f"amortized p50={stats['p50_us']:6.2f}us | p95={stats['p95_us']:6.2f}us | p99={stats['p99_us']:6.2f}us"
        )


if __name__ == "__main__":
    main()
