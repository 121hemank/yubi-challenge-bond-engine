# Synthetic Sample Data

**All files in `data/` are 100% synthetic** and created solely for deterministic
demonstration, CLI testing, and reproducibility. They do not represent live
market quotes or real securities.

- `sample_curve.json` — Synthetic par yield curve as of `2025-01-15`.
- `sample_bond_fixed.json` — Synthetic 5-year fixed-rate bullet term sheet.
- `sample_bonds.json` — Synthetic batch portfolio covering fixed, zero-coupon,
  amortising, floating-rate, and callable bonds.
- `sample_demand.json` — Synthetic `(price, quantity)` demand observations
  generated from $Q = 10000 \cdot P^{-1.5}$ with deterministic seeded log-noise.
