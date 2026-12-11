"""Ported from strata-fit-v6-imputation-py test/test_mice_sklearn_equivalence.py
(main @ 09de91d, PR #11).

Lines marked META-ALGO differ from the original.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# META-ALGO: imports from this repo
from strata_fit_v6_meta_algo_py.central import main
from strata_fit_v6_meta_algo_py.imputation import MiceImputer, fit_mice_model
from strata_fit_v6_meta_algo_py.local_client import InProcessAlgorithmClient

sklearn = pytest.importorskip("sklearn")
from sklearn.experimental import enable_iterative_imputer  # noqa: E402,F401
from sklearn.impute import IterativeImputer  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

COLUMNS = ["A", "B", "C", "D", "E"]


def _split(frame: pd.DataFrame, n_sites: int):
    return [
        frame.iloc[idx].reset_index(drop=True)
        for idx in np.array_split(np.arange(len(frame)), n_sites)
    ]


def _make_sites(seed: int = 0, n: int = 450, n_sites: int = 3):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2))
    data = np.column_stack(
        [
            2 * z[:, 0] + rng.normal(size=n),
            z[:, 0] + z[:, 1] + 0.3 * rng.normal(size=n),
            3 * z[:, 1] + rng.normal(size=n),
            z[:, 0] - z[:, 1] + 0.5 * rng.normal(size=n),
            rng.normal(size=n) + z[:, 1],
        ]
    )
    # different missingness per column so the imputation order is non-trivial
    for j, frac in enumerate([0.30, 0.05, 0.20, 0.10, 0.15]):
        data[rng.random(n) < frac, j] = np.nan
    frame = pd.DataFrame(data, columns=COLUMNS)
    return frame, _split(frame, n_sites)


def _fit(sites, max_iter):
    # META-ALGO: fit through fit_mice_model, nodes simulated in-process
    imputer = MiceImputer()
    return fit_mice_model(
        lambda state: [imputer.compute(site, COLUMNS, global_state=state) for site in sites],
        columns=COLUMNS,
        max_iter=max_iter,
    )


@pytest.mark.parametrize("max_iter", [1, 3, 10])
def test_federated_mice_matches_sklearn_ols(max_iter: int) -> None:
    pooled, sites = _make_sites()
    model = _fit(sites, max_iter)

    imputer = MiceImputer()
    federated = pd.concat([imputer.impute(site.copy(), model) for site in sites])[COLUMNS]

    local = IterativeImputer(
        estimator=LinearRegression(), max_iter=max_iter, tol=0.0, random_state=0
    ).fit_transform(pooled.to_numpy())

    # Gate 02: tolerance 1e-3 -> 1e-6 (G01-16) -> 1e-9 (G02-02, ridge term removed;
    # set before the comparison, see evidence/g02/results/mice-ridge/tolerances.txt)
    np.testing.assert_allclose(federated.to_numpy(), local, atol=1e-9, rtol=0)


def test_state_contains_full_sequence_and_order() -> None:
    _, sites = _make_sites()
    model = _fit(sites, 4)
    state = model["state"]

    assert len(state["estimate_sequence"]) == 4 * len(COLUMNS)
    assert sorted(state["feature_order"]) == list(range(len(COLUMNS)))
    # ascending missingness: B (5%) first, A (30%) last
    assert state["feature_order"][0] == 1 and state["feature_order"][-1] == 0
    assert len(state["global_estimates"]) == len(COLUMNS)


def test_result_is_independent_of_the_site_split() -> None:
    pooled, sites3 = _make_sites(n_sites=3)
    sites4 = _split(pooled, 4)
    imputer = MiceImputer()
    out3 = pd.concat([imputer.impute(s.copy(), _fit(sites3, 3)) for s in sites3])[COLUMNS]
    out4 = pd.concat([imputer.impute(s.copy(), _fit(sites4, 3)) for s in sites4])[COLUMNS]
    np.testing.assert_allclose(out3.to_numpy(), out4.to_numpy(), atol=1e-8)


def test_legacy_models_without_sequence_still_impute() -> None:
    _, sites = _make_sites()
    model = _fit(sites, 3)
    legacy = {**model, "state": {
        "initial_means": model["state"]["initial_means"],
        "global_estimates": model["state"]["global_estimates"],
    }}
    out = MiceImputer().impute(sites[0].copy(), legacy)
    assert not out[COLUMNS].isna().any().any()


# META-ALGO: additional test - full central flow with MICE through the in-process client
def test_central_flow_runs_iterative_mice_end_to_end() -> None:
    _, sites = _make_sites(n=150)
    for site in sites:
        site["pat_ID"] = range(len(site))
        site["outcome"] = (site["B"].fillna(0.0) > 0).astype(int)
    result = main(
        client=InProcessAlgorithmClient(sites),
        columns=COLUMNS,
        run_validation=False,
        imputation_strategy="mice",
        imputation_max_iter=2,
        final_model="sklearn_linear",
        final_model_config={"predictors": COLUMNS, "outcome": "outcome", "n_local_iterations": 4},
    )
    state = result["imputation_metrics"]["state"]
    assert len(state["estimate_sequence"]) == 2 * len(COLUMNS)
    assert result["imputation_metrics"]["parameters"]["max_iter"] == 2
    assert result["final_result"]["partials"]


# META-ALGO (Gate 02, G02-02): the pooled solve of one regression, and MICE when two
# columns are never observed together. Tolerances were fixed before the comparison
# (evidence/g02/results/mice-ridge/tolerances.txt).
N_ROWS, RANK_TOL = 400, 1e-6
_rng = np.random.default_rng(20261211)
_BASE, _NEW = _rng.normal(size=(N_ROWS, 3)), _rng.normal(size=(200, 3))
_Y = _BASE @ [1.5, -2.0, 0.5] + _rng.normal(scale=0.3, size=N_ROWS)

# name -> (design from the (m, 3) base columns, absolute tolerance)
SOLVER_CASES = {
    "full_rank": (lambda b, r: b, 1e-9),
    "duplicate_column": (lambda b, r: np.c_[b, b[:, 0]], 1e-9),
    "constant_column": (lambda b, r: np.c_[b, np.full(len(b), 7.0)], 1e-9),
    "exact_linear_combination": (lambda b, r: np.c_[b, 2 * b[:, 0] - b[:, 1] + 3.0], 1e-9),
    "unscaled_large_magnitudes": (lambda b, r: b * [1e4, 1.0, 50.0] + [1e5, 0.0, 2000.0], 1e-9),
    # 1e-7 is below the rank cutoff: both sides treat the design as rank-deficient
    "near_collinear_1e-7": (lambda b, r: np.c_[b, b[:, 0] + 1e-7 * r.normal(size=len(b))], 1e-9),
    # 1e-5 is above the cutoff: identifiable, but cond(centred X) ~ 2e5 and the normal
    # equations square it (bound ~ cond^2 * eps = 1e10 * 2.2e-16)
    "collinear_1e-5": (lambda b, r: np.c_[b, b[:, 0] + 1e-5 * r.normal(size=len(b))], 1e-5),
}


@pytest.mark.parametrize("case", SOLVER_CASES)
def test_pooled_regression_matches_pooled_ols(case: str) -> None:
    make, atol = SOLVER_CASES[case]
    X, X_new = make(_BASE, np.random.default_rng(1)), make(_NEW, np.random.default_rng(2))
    frame = pd.DataFrame(np.c_[_Y, X]).add_prefix("c")
    columns = list(frame.columns)

    # production: node payloads (compute) and pooled solve (aggregate), 3 nodes
    imputer = MiceImputer()
    state = {"initial_means": {}, "estimate_sequence": [], "target_feat_idx": 0}
    payloads = [imputer.compute(site, columns, global_state=state) for site in _split(frame, 3)]
    estimate = imputer.aggregate(payloads, columns)["global_estimates"][0]
    assert estimate["neighbor_indices"] == list(range(1, len(columns)))

    def federated(rows):
        return estimate["intercept"] + rows @ np.asarray(estimate["coef"])

    # independent references on the concatenated data: sklearn, and least squares on the
    # centred design with singular values below RANK_TOL * largest treated as zero
    sk = LinearRegression().fit(X, _Y)
    slopes = np.linalg.lstsq(X - X.mean(0), _Y - _Y.mean(), rcond=RANK_TOL)[0]

    def lstsq(rows):
        return _Y.mean() + (rows - X.mean(0)) @ slopes

    # identifiable quantities only: fitted values and predictions for new rows with the
    # same structure (coefficients are not unique for rank-deficient designs)
    for rows in (X, X_new):
        np.testing.assert_allclose(federated(rows), sk.predict(rows), atol=atol, rtol=0)
        np.testing.assert_allclose(federated(rows), lstsq(rows), atol=atol, rtol=0)


def _disjoint_rows():
    frame, _ = _make_sites()
    frame.loc[frame["A"].notna(), "B"] = np.nan
    return frame, _split(frame, 3)


def _disjoint_sites():
    frame, sites = _make_sites()
    sites[0]["B"] = np.nan
    sites[1]["A"] = np.nan
    sites[2]["A"] = np.nan
    return pd.concat(sites, ignore_index=True), sites


@pytest.mark.parametrize("make", [_disjoint_rows, _disjoint_sites], ids=["rows", "sites"])
@pytest.mark.parametrize("max_iter", [1, 5])
def test_mice_with_columns_never_observed_together(make, max_iter: int) -> None:
    """A and B are never observed in the same row (a variable not recorded at some
    centres). In the first regressions the other column is mean-filled, i.e. constant,
    so the pooled design is rank-deficient. The former ridge solve (intercept penalised)
    gave the constant column a non-zero coefficient; the chain then fitted spurious
    coefficients and imputed B up to ~1e3 away from sklearn."""
    pooled, sites = make()
    model = _fit(sites, max_iter)
    federated = pd.concat([MiceImputer().impute(site.copy(), model) for site in sites])[COLUMNS]
    local = IterativeImputer(
        estimator=LinearRegression(), max_iter=max_iter, tol=0.0, random_state=0
    ).fit_transform(pooled.to_numpy())
    np.testing.assert_allclose(federated.to_numpy(), local, atol=1e-9, rtol=0)
