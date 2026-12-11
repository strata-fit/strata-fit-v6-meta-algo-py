# Cox reference cases (oracle level 1)

Small single-row-per-patient datasets with independent expected results.

| File | Role |
|---|---|
| `make_cases.py` | Writes `cases/*.csv`. Explicit proportional-hazards process, seed `20261211`, n = 60, 3 nodes. No package code. |
| `reference.R` | R 4.3.3, `survival` 3.5.8, `coxph(ties = "breslow")`. Writes `terms.csv` (per term) and `models.csv` (n, events, df, log-likelihood, AIC). |
| `../../test_cox_reference.py` | Fits each case with the production federated workflow (3 nodes and pooled) and compares. |

| Case | What it checks | R result |
|---|---|---|
| `basic` | Ordinary fit with tied event times | 4 terms |
| `constant` | A covariate with no variation (like `Serology_Missing`) | that term NA |
| `collinear` | `sero_any = sero_either + sero_both` | `sero_any` NA |
| `empty_reference` | Three category dummies, nobody in the reference group (like diagnosis year without < 2006) | last dummy NA |
| `missing_covariate` | Age missing for 3 patients with events and 2 without | complete-case: n 55, 26 events |
| `locally_constant` | `female` constant within node 0 but not overall | estimable (the check must be global) |
| `basic_one_step` | One Newton step (not converged); inference evaluated at that estimate | `init`, `iter.max = 0` |
| `no_events` | All censored | no model |

Tolerances (fixed before comparison): coefficient, SE, z, p 1e-5 absolute; confidence limits 1e-5 relative; log-likelihood and AIC 1e-6 absolute.

Regenerate (from the repository root):

```
python tests/reference/cox/make_cases.py
Rscript tests/reference/cox/reference.R
```
