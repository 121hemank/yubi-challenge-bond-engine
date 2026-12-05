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

2. **Phase 2 — US Government Bond Good Friday rule (`src/bondengine/calendars.py`)**
   - **What happened**: `test_quantlib_parity_target_and_us_govt_2020_to_2030` failed on `2021-04-02` (Good Friday) because `US_GOVT` marked it as a holiday while QuantLib `UnitedStates(GovernmentBond)` marked it a business day.
   - **Diagnosis**: US Treasury/SIFMA markets stay open on Good Friday when it falls on the first Friday of April (coinciding with the Nonfarm Payrolls release, e.g., `2021-04-02`, `2023-04-07`, `2026-04-03`).
   - **Fix**: Updated `_us_govt_holidays_for_year` to exclude Good Friday when `good_friday.month == 4 and good_friday.day <= 7`. Also updated New Year's Day and Veterans Day observance in `US_GOVT` (`2021-12-31`, `2023-11-10`, `2027-12-31`, `2028-11-10`) so Saturday occurrences shift only on Sunday->Monday, matching SIFMA / QuantLib `UnitedStates(GovernmentBond)`.

3. **Phase 2 — Adjusted accrual stub collapse (`src/bondengine/schedule.py`)**
   - **What happened**: `test_schedule_invariants_and_quantlib_parity` failed when `issue_date=2015-01-01` (TARGET holiday) rolled forward under `Following` onto the first coupon `2015-01-02`, raising `ValueError` on `acc_end == acc_start`.
   - **Diagnosis**: When `accrual_adjusted=True`, business-day adjustment can merge a 1-day holiday stub into the adjacent boundary (QuantLib deduplicates consecutive equal adjusted dates).
   - **Fix**: Skipped collapsed zero-length adjusted periods (`acc_end == acc_start`), re-indexed remaining periods, and raised `ValueError` only if no non-empty periods remain.

4. **Phase 3 — `30/360` step-by-step discounting drift on 31st-day payment rolls (`src/bondengine/pricing.py` & `tests/test_pricing.py`)**
   - **What happened**: After fixing an unordered `set` zip in `test_quantlib_parity_fixed_bonds`, Hypothesis found a discrepancy (`85.116598` vs QuantLib `85.141017`) on a `30/360 Bond Basis` `Preceding` bond where `2022-01-01` rolled to `2021-12-31` and `2023-01-01` rolled to `2022-12-30`.
   - **Diagnosis**: `30/360` is not additive across intermediate `31`-day dates (`yf(2020-01-01, 2021-12-31) + yf(2021-12-31, 2022-12-30) = 2.0 != 1.997222`), and for a settlement on day `31` (`2020-08-31`) direct `yf(settle, cf0)` differs by 1 day from `yf(accrual_start, cf0) - yf(accrual_start, settle)`. QuantLib discounts non-ICMA coupons using `t0 = yf(accrual_start, cf0) - yf(accrual_start, settle)` for the first coupon and `t0 + yf(cf0, cf_k)` for subsequent cash flows, and steps coupon-by-coupon only for `Actual/Actual ICMA`.
   - **Fix**: Updated `_discount_times` to compute `t0 = yf(cf0.accrual_start, cf0.payment_date) - yf(cf0.accrual_start, settlement_date)` and `t_k = t0 + yf(cf0.payment_date, cf_k.payment_date)` for non-ICMA day counts, while keeping step-by-step coupon-reference accumulation for `Actual/Actual ICMA`.

5. **Phase 4 — `30/360` `cf0` on day `31` & periodic Z-spread compounding (`src/bondengine/pricing.py`)**
   - **What happened**: Hypothesis caught a `30/360 Bond Basis` `Preceding` failure (`2023-01-01` -> `2024-01-01`, quarterly) where `cf0.payment_date` rolled to `2023-03-31`, and `test_z_spread_round_trip_and_quantlib_parity` failed on semiannual Z-spread (`0.004088` vs QuantLib `0.004180`).
   - **Diagnosis**: (a) Measuring subsequent `30/360` times from `cf0.payment_date = 2023-03-31` introduced `31`-day non-additivity; anchoring from `cf0.accrual_start` (`yf(anchor, cf_k.payment_date) - yf(anchor, settle)`) handles both `31`-day settlements and `31`-day `cf0` rolls. (b) Periodic Z-spread shifts the periodic zero rate `(1 + (r_f(t) + z)/f)^(-f*t)`, not `DF(t) * (1 + z/f)^(-f*t)`.
   - **Fix**: Anchored non-ICMA `_discount_times` to `cf0.accrual_start` minus accrued fraction, and updated `_curve_pv_and_deriv` and Z-spread lower-bound bracketing to add periodic Z-spread directly to the curve's periodic zero rate.

6. **Post-Phase 7 Audit — Unpinned GitHub Actions runner broke pinned Python `3.12.10` (`.github/workflows/ci.yml`)**
   - **What happened**: CI run #7 passed `make-run`, while the `test` job failed at `actions/setup-python@v5` with: `The version '3.12.10' with architecture 'x64' was not found for Ubuntu 26.04`.
   - **Diagnosis**: Pinning `python-version: "3.12.10"` while leaving the runner unpinned as `runs-on: ubuntu-latest` exposed the job when `ubuntu-latest` moved to Ubuntu 26.04, which lacked a `3.12.10` binary cache in `setup-python`.
   - **Fix**: Pinned `runs-on: ubuntu-24.04` for both `test` and `make-run` jobs in `.github/workflows/ci.yml` while keeping `python-version: "3.12.10"` pinned.

7. **Post-Audit Review — Non-positive `clean_price` accepted when `clean_price + accrued > 0` (`src/bondengine/pricing.py`)**
   - **What happened**: Found in a code review by Claude: `yield_to_maturity` and `z_spread` only checked `target_dirty <= 0.0`, so `clean_price <= 0.0` (e.g. `0.0` or `-0.5`) was silently accepted whenever accrued interest exceeded `|clean_price|`.
   - **Diagnosis**: Input price positivity should be validated directly on the supplied `clean_price` or `dirty_price` before adding accrued interest.
   - **Fix**: Added an explicit `float(raw_input) <= 0.0` check in both `yield_to_maturity` and `z_spread` raising `SolverConvergenceError` (a `ValueError` subclass) with a clear `clean_price`/`dirty_price` error message, plus regression tests in `tests/test_pricing.py`.
