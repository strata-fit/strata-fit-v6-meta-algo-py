"""Write the small Cox reference datasets (Gate 02, oracle level 1).

Independent of the package: no production code is imported. One row per
patient. The data-generating process is an explicit proportional-hazards
model, so every case has a known true coefficient vector:

    hazard(t | x) = lambda0 * exp(x' beta_true)    (exponential baseline)
    T = Exp(rate = lambda0 * exp(x' beta_true)),  C = Uniform(3, 36) months
    time = ceil(min(T, C)) in whole months  -> tied event times, as in STRATA-FIT

Columns: pat_ID, node (federated partition 0/1/2), time, event, covariates.
R `survival::coxph` (see reference.R) provides the expected results.

Run:  python tests/reference/cox/make_cases.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261211
N = 60
BETA_TRUE = {"age10": 0.30, "female": -0.30, "sero_either": 0.40, "sero_both": 0.70}
LAMBDA0 = 1 / 30  # baseline: median survival ~21 months at x = 0
OUT = Path(__file__).parent / "cases"


def base_case(rng: np.random.Generator) -> pd.DataFrame:
    age10 = rng.normal(0.0, 1.2, N)  # age in decades, centred at 55 years
    female = rng.binomial(1, 0.7, N)
    sero = rng.choice(3, size=N, p=[0.3, 0.3, 0.4])  # 0 negative, 1 either, 2 both
    x = pd.DataFrame(
        {
            "age10": age10,
            "female": female,
            "sero_either": (sero == 1).astype(int),
            "sero_both": (sero == 2).astype(int),
        }
    )
    linear = sum(BETA_TRUE[name] * x[name] for name in BETA_TRUE)
    event_time = rng.exponential(1.0 / (LAMBDA0 * np.exp(linear)))
    censor_time = rng.uniform(3, 36, N)
    return pd.DataFrame(
        {
            "pat_ID": np.arange(N),
            "node": np.arange(N) % 3,
            "time": np.ceil(np.minimum(event_time, censor_time)),
            "event": (event_time <= censor_time).astype(int),
            **x,
        }
    )


def main() -> None:
    rng = np.random.default_rng(SEED)
    base = base_case(rng)
    cases = {"basic": base}

    # A covariate with no variation at all (like Serology_Missing when no
    # serology is missing): not estimable.
    cases["constant"] = base.assign(sero_missing=0)

    # An exact linear combination of other covariates: not estimable.
    cases["collinear"] = base.assign(sero_any=base["sero_either"] + base["sero_both"])

    # Three category dummies with an EMPTY reference category: every patient
    # is in exactly one of the three, so the dummies sum to 1 (absorbed by
    # the baseline hazard). Mirrors the diagnosis-year dummies when nobody
    # was diagnosed before 2006.
    year_group = rng.choice(3, size=N)
    cases["empty_reference"] = base.assign(
        year_a=(year_group == 0).astype(int),
        year_b=(year_group == 1).astype(int),
        year_c=(year_group == 2).astype(int),
    )

    # Missing covariate values, including patients with an event.
    # Expected: complete-case analysis (R default na.omit).
    missing = base.copy()
    event_rows = missing.index[missing["event"] == 1][:3]
    censored_rows = missing.index[missing["event"] == 0][:2]
    missing.loc[[*event_rows, *censored_rows], "age10"] = np.nan
    cases["missing_covariate"] = missing

    # Constant within node 0 but varying overall: estimable. The
    # estimability check must be global, not per node.
    local_constant = base.copy()
    local_constant.loc[local_constant["node"] == 0, "female"] = 1
    cases["locally_constant"] = local_constant

    # No events at all: no Cox model exists.
    cases["no_events"] = base.assign(event=0)

    # Stratified-model cases (stratum = node). They modify the base case
    # deterministically, without drawing from the generator, so the cases
    # above are unchanged.
    # A node-level characteristic (like "academic centre"): constant within
    # every node, varying between nodes. Estimable without strata, not
    # estimable with strata(node).
    cases["centre_level"] = base.assign(academic=(base["node"] != 2).astype(int))

    # A node with patients but no events: its stratum contributes nothing to
    # the stratified likelihood, but its patients still count in n.
    cases["zero_event_node"] = base.assign(event=np.where(base["node"] == 2, 0, base["event"]))

    # A small stratum: node 2 keeps only its first event.
    node2_events = base.index[(base["node"] == 2) & (base["event"] == 1)]
    single = base.copy()
    single.loc[node2_events[1:], "event"] = 0
    cases["single_event_node"] = single

    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in cases.items():
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
