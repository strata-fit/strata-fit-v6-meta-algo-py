"""Federated Cox regression vs an independent R reference (Gate 02, oracle level 1).

Data: ``tests/reference/cox/cases/*.csv`` (``make_cases.py``, explicit
proportional-hazards process, fixed seed). Expected values:
``tests/reference/cox/terms.csv`` and ``models.csv``, written by R
``survival::coxph`` (Breslow ties) via ``reference.R``. No production code is
used to make the expected values.

Each case is fitted by the production workflow with the patients split over
three nodes (column ``node``) and, separately, with all patients in one node.

Tolerances, fixed before the comparison (Gate 01 methodology, section 11):
    coefficient, SE, z, p : 1e-5 absolute
    confidence limits     : 1e-5 relative
    log-likelihood, AIC   : 1e-6 absolute

Expected failures (strict) mark defects from ``evidence/g01/defects.md``; each
correction removes its marker.
"""

from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

from strata_fit_v6_meta_algo_py.contracts import CoxFinalConfig
from strata_fit_v6_meta_algo_py.imputation import ImputationStrategyEnum
from strata_fit_v6_meta_algo_py.local_client import InProcessAlgorithmClient
from strata_fit_v6_meta_algo_py.methods import _run_cox_with_imputation

REFERENCE = Path(__file__).parent / "reference" / "cox"
TERMS = pd.read_csv(REFERENCE / "terms.csv")
MODELS = pd.read_csv(REFERENCE / "models.csv").set_index("case")

COVARIATES = {
    "basic": ["age10", "female", "sero_either", "sero_both"],
    "constant": ["age10", "female", "sero_either", "sero_both", "sero_missing"],
    "collinear": ["age10", "female", "sero_either", "sero_both", "sero_any"],
    "empty_reference": ["age10", "female", "year_a", "year_b", "year_c"],
    "missing_covariate": ["age10", "female", "sero_either", "sero_both"],
    "locally_constant": ["age10", "female", "sero_either", "sero_both"],
}


def fit(case: str, *, pooled: bool = False, max_iterations: int = 50, reverse: bool = False) -> Dict[str, Any]:
    """Run the production federated Cox workflow in-process on one case."""
    data = pd.read_csv(REFERENCE / "cases" / f"{case.removesuffix('_one_step')}.csv")
    nodes: List[pd.DataFrame] = [data] if pooled else [part for _, part in data.groupby("node")]
    if reverse:
        nodes = nodes[::-1]
    config = CoxFinalConfig(
        time_col="time",
        outcome_col="event",
        expl_vars=COVARIATES.get(case.removesuffix("_one_step"), COVARIATES["basic"]),
        preprocess_raw_data=False,
        max_iterations=max_iterations,
        tolerance=1e-9,
        cohort={},
    )
    with contextlib.redirect_stdout(io.StringIO()):
        return _run_cox_with_imputation(
            InProcessAlgorithmClient(nodes),
            list(range(len(nodes))),
            config,
            {},
            ImputationStrategyEnum.MEAN_IMPUTER,
        )


def expected_terms(case: str) -> pd.DataFrame:
    return TERMS[TERMS["case"] == case].set_index("term")


def assert_terms_match(case: str, result: Dict[str, Any], *, with_ci: bool) -> None:
    rows = {row["variable"]: row for row in result["coefficients"]}
    expected = expected_terms(case)
    assert list(rows) == list(expected.index)
    for term, ref in expected.iterrows():
        row = rows[term]
        if pd.isna(ref["coef"]):
            # R: aliased / not estimable. Production must say so, not report a number.
            assert row["estimable"] is False, term
            for key in ("coef", "hazard_ratio", "standard_error", "z_value", "p_value", "lower_ci", "upper_ci"):
                assert row[key] is None, (term, key)
            continue
        assert row["coef"] == pytest.approx(ref["coef"], abs=1e-5), term
        assert row["standard_error"] == pytest.approx(ref["se"], abs=1e-5), term
        assert row["z_value"] == pytest.approx(ref["z"], abs=1e-5), term
        assert row["p_value"] == pytest.approx(ref["p"], abs=1e-5), term
        if with_ci:
            assert row["lower_ci"] == pytest.approx(ref["lower_ci"], rel=1e-5), term
            assert row["upper_ci"] == pytest.approx(ref["upper_ci"], rel=1e-5), term


def assert_model_matches(case: str, result: Dict[str, Any]) -> None:
    ref = MODELS.loc[case]
    assert result["n_observations"] == ref["n"]
    assert result["n_events"] == ref["nevent"]
    assert result["degrees_of_freedom"] == ref["df"]
    assert result["log_likelihood"] == pytest.approx(ref["loglik"], abs=1e-6)
    assert result["aic"] == pytest.approx(ref["aic"], abs=1e-6)


G01_03 = pytest.mark.xfail(strict=True, reason="G01-03: non-estimable terms reported as numbers (pinv)")
G01_04 = pytest.mark.xfail(strict=True, reason="G01-04: events and z-sums include rows dropped from risk sets")
NEW_OUTPUTS = pytest.mark.xfail(strict=True, reason="G01-04: analysed n, events and log-likelihood not reported")
ROUNDED_CI = pytest.mark.xfail(strict=True, reason="G02-01: CI computed from rounded coef/SE and z = 1.96")

ESTIMATE_CASES = [
    "basic",
    pytest.param("constant", marks=G01_03),
    pytest.param("collinear", marks=G01_03),
    pytest.param("empty_reference", marks=G01_03),
    pytest.param("missing_covariate", marks=G01_04),
    "locally_constant",
]


@pytest.mark.parametrize("case", ESTIMATE_CASES)
def test_federated_cox_estimates_match_r(case: str) -> None:
    assert_terms_match(case, fit(case), with_ci=False)


@pytest.mark.parametrize("case", ["basic", "locally_constant"])
@ROUNDED_CI
def test_federated_cox_confidence_intervals_match_r(case: str) -> None:
    assert_terms_match(case, fit(case), with_ci=True)


@pytest.mark.parametrize("case", ["basic", "locally_constant"])
@NEW_OUTPUTS
def test_federated_cox_fit_statistics_match_r(case: str) -> None:
    assert_model_matches(case, fit(case))


def test_federated_equals_pooled_and_is_node_order_invariant() -> None:
    federated = fit("basic")
    pooled = fit("basic", pooled=True)
    reversed_nodes = fit("basic", reverse=True)
    for a, b, c in zip(federated["coefficients"], pooled["coefficients"], reversed_nodes["coefficients"]):
        assert a["coef"] == pytest.approx(b["coef"], abs=1e-10)
        assert a["coef"] == pytest.approx(c["coef"], abs=1e-10)
        assert a["standard_error"] == pytest.approx(b["standard_error"], abs=1e-10)


@pytest.mark.xfail(strict=True, reason="G01-05: SE and AIC evaluated at the previous iterate")
def test_inference_is_evaluated_at_the_returned_coefficients() -> None:
    """One Newton step only: a deliberately non-converged fit.

    R reference: coxph(iter.max = 1) for the step, then coxph(init = that beta,
    iter.max = 0) for log-likelihood and SE evaluated AT the returned beta.
    """
    result = fit("basic_one_step", max_iterations=1)
    assert result["converged"] is False
    assert_terms_match("basic_one_step", result, with_ci=False)
    assert result["aic"] == pytest.approx(MODELS.loc["basic_one_step", "aic"], abs=1e-6)


@pytest.mark.xfail(strict=True, reason="G01-02: no events returns a placeholder or empty model without a status")
def test_no_events_is_an_explicit_status() -> None:
    result = fit("no_events")
    assert result["status"] == "no_events"
    assert result["coefficients"] == []
    assert result["aic"] is None
    assert not any(math.isfinite(row.get("coef") or math.nan) for row in result["coefficients"])
