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
