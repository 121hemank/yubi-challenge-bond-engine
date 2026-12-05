# AI Assistance Log

## Tooling Note
- **Assistant used**: Google **Antigravity** (not OpenCode).
- **Workflow**: Phased pair-engineering with tests, real command outputs, and git commits per phase.
- **Policy**: Only real errors, incorrect assumptions, or bugs caught during implementation or review are recorded below.

---

## Incidents

1. **Phase 1 — Hypothesis QuantLib ICMA parity test precondition (`tests/test_daycount.py`)**
   - **What happened**: `test_quantlib_parity_icma_semiannual` failed on its initial run with QuantLib `RuntimeError: invalid reference period` for `(2000-07-01, 2000-07-02)` against reference `(2000-01-01, 2000-07-01)`.
   - **Diagnosis**: Unlike `daycount.year_fraction`, QuantLib's `ActualActual(ISMA).yearFraction(d1, d2, refStart, refEnd)` rejects spans where `d1 >= refEnd`, `d2 <= refStart`, or `d1 < refStart < refEnd < d2`.
   - **Fix**: Constrained the Hypothesis parity generator in `tests/test_daycount.py` to valid QuantLib ICMA front-stub and back-stub/regular intervals relative to `[ref_start, ref_end]`.
