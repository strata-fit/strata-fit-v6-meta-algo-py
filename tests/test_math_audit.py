"""Mathematical audit of the federated survival pipeline.

Purpose
-------
Check, on small synthetic data, that the federated code computes what it
claims to compute. Each section below maps to a finding ID in
``FEDERATED_LOCAL_ALIGNMENT_PLAN.md`` (§2 and Appendix A).

How to read the results
-----------------------
* Tests WITHOUT a marker are correctness guarantees that hold today
  (e.g. the federated Cox arithmetic equals a pooled reference).
  These are IMPLEMENTATION checks on identical synthetic inputs, so they use
  tight tolerances. Comparison with partners' local results uses different,
  looser criteria and lives outside this file.
* Tests marked ``xfail(strict=True)`` document a KNOWN DEFECT. They assert the
  *correct* behaviour, so they fail today. When a fix lands they start
  passing, ``strict=True`` turns that into a failure, and the marker must be
  removed - so the plan and the code cannot silently drift apart.

How to run
----------
    .venv/bin/python -m pytest tests/test_math_audit.py -v     # as tests
    .venv/bin/python tests/test_math_audit.py                  # JSON report

The JSON report reproduces the numbers quoted in the plan. The report captured
at commit 7b0ccc1 is stored in ``tests/fixtures/math_audit_baseline_7b0ccc1.json``.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
from v6_federated_core import MethodContext

from strata_fit_v6_meta_algo_py.contracts import CoxFinalConfig
from strata_fit_v6_meta_algo_py.cox import StratumDerivativesInput, stratum_derivatives_handler
from strata_fit_v6_meta_algo_py.imputation import ImputationStrategyEnum, MeanImputer
from strata_fit_v6_meta_algo_py.local_client import InProcessAlgorithmClient
from strata_fit_v6_meta_algo_py.methods import _run_cox_with_imputation
from strata_fit_v6_meta_algo_py.preprocessing import derive_paper_cox_covariates


# =============================================================================
# Shared synthetic data and an independent reference implementation
# =============================================================================
#
# One continuous covariate x, true log-hazard ratio 0.65.
# Event times are rounded UP to whole months, so there are tied event times,
# like real STRATA-FIT visit data. Censoring is uniform on 3..24 months.

SEED = 782
N_PATIENTS = 90


def make_survival_data(seed: int = SEED, n: int = N_PATIENTS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    event_time = np.ceil(rng.exponential(12 * np.exp(-0.65 * x)))
    censor_time = rng.integers(3, 25, size=n)
    return pd.DataFrame(
        {
            "pat_ID": np.arange(n),
            "time": np.minimum(event_time, censor_time),
            "event": (event_time <= censor_time).astype(int),
            "x": x,
        }
    )


def breslow_log_likelihood(beta: np.ndarray, data: pd.DataFrame) -> float:
    """Cox partial log-likelihood with Breslow tie handling, written from the formula.

        l(beta) = sum_events x_i * beta  -  sum_t d_t * log( sum_{j: T_j >= t} exp(x_j * beta) )

    where d_t is the number of events at distinct event time t. This is
    deliberately independent of the package code so it can serve as a reference.
    """
    x = data["x"].to_numpy()
    t = data["time"].to_numpy()
    is_event = data["event"].to_numpy().astype(bool)

    total = float(x[is_event].sum() * beta[0])
    for event_time in np.unique(t[is_event]):
        d_t = np.sum(is_event & (t == event_time))
        risk_set = t >= event_time
        total -= d_t * np.log(np.exp(x[risk_set] * beta[0]).sum())
    return total


def split_into_nodes(data: pd.DataFrame, n_nodes: int = 3) -> List[pd.DataFrame]:
    """Split rows into contiguous chunks, each acting as one federated node."""
    return [data.iloc[idx] for idx in np.array_split(np.arange(len(data)), n_nodes)]


def fit_federated_cox(datasets: List[pd.DataFrame], max_iterations: int = 10) -> Dict[str, Any]:
    """Run the real federated Cox workflow in-process, one dataset per node.

    No imputation is applied (empty global metrics, all covariates complete),
    and raw-data preprocessing is off, so only the Cox arithmetic is tested.
    """
    config = CoxFinalConfig(
        time_col="time",
        outcome_col="event",
        expl_vars=["x"],
        preprocess_raw_data=False,
        max_iterations=max_iterations,
        cohort={},
    )
    with contextlib.redirect_stdout(io.StringIO()):  # silence node logging
        return _run_cox_with_imputation(
            InProcessAlgorithmClient(datasets),
            list(range(len(datasets))),
            config,
            {},
            ImputationStrategyEnum.MEAN_IMPUTER,
        )


# =============================================================================
# Section 1 - Mean imputation aggregate (findings B1, P1)
# =============================================================================
#
# Two patients, one variable x, six visits:
#   * "all missing":    patient a has x missing at all 4 visits; b has 4, 4.
#                        Observed-value mean = 4.0.
#   * "partly missing": patient a has 2 then 3 missing; b has 8, 8.
#                        Observed-value mean = (2 + 8 + 8) / 3 = 6.0.
#
# The node payload holds per-patient means plus visit counts n. The central
# step then weights each patient mean by n (ALL visits, not observed ones)
# and treats an all-missing patient's mean as 0. Both are wrong for an
# observed-value mean, and sending per-patient rows is a privacy defect.

MEAN_CASES = {
    "all_missing_patient": [np.nan, np.nan, np.nan, np.nan, 4.0, 4.0],
    "partial_missing": [2.0, np.nan, np.nan, np.nan, 8.0, 8.0],
}


def audit_mean_imputation(values: List[float]) -> Dict[str, Any]:
    df = pd.DataFrame({"pat_ID": ["a"] * 4 + ["b"] * 2, "x": values})
    imputer = MeanImputer()
    node_payload = imputer.compute(df, ["x"])  # what leaves the node
    global_metric = imputer.aggregate([node_payload], ["x"])  # central step
    return {
        "actual_mean": float(global_metric["x"][0]),
        "observed_mean": float(df["x"].mean()),  # pandas skips NaN: the correct value
        "payload_keys": list(node_payload),
    }


@pytest.mark.parametrize("case", list(MEAN_CASES))
def test_mean_imputation_equals_observed_mean(case: str) -> None:
    result = audit_mean_imputation(MEAN_CASES[case])
    assert result["actual_mean"] == pytest.approx(result["observed_mean"])


def test_mean_imputation_payload_is_node_level_only() -> None:
    # Dropping the pat_ID column alone is not enough: any per-patient row
    # (e.g. one mean and visit count per patient) is still patient-level data.
    # A node-level payload holds exactly one value per variable/statistic.
    df = pd.DataFrame({"pat_ID": ["a"] * 4 + ["b"] * 2, "x": MEAN_CASES["partial_missing"]})
    payload = MeanImputer().compute(df, ["x"])
    assert "pat_ID" not in payload
    for statistic in payload.values():
        values = statistic.values() if isinstance(statistic, dict) else [statistic]
        assert len(list(values)) == 1


def test_mean_of_all_missing_variable_is_undefined() -> None:
    # If nothing is observed anywhere there is no mean. Returning 0.0 would
    # silently impute every value as zero (e.g. DAS28 = 0, i.e. remission).
    imputer = MeanImputer()
    payload = imputer.compute(pd.DataFrame({"pat_ID": ["a", "b"], "x": [np.nan, np.nan]}), ["x"])
    assert np.isnan(imputer.aggregate([payload], ["x"])["x"][0])


# =============================================================================
# Section 2 - Mean-imputed categorical covariates (finding E1)
# =============================================================================
#
# Mean imputation turns binary/categorical fields into fractions, e.g.
#   Sex = 2/3            -> coded Sex_Female = 0 (patient becomes "male")
#   Year_diagnosis = 2010.4 -> falls between the 2006-2010 and 2011-2015 bins,
#                              so all year indicators are 0, which is exactly
#                              the coding of the <2006 REFERENCE group.
# A fractional value must not silently map onto a valid category.

def audit_categorical_encoding() -> Dict[str, Any]:
    imputed_row = pd.DataFrame(
        {"Sex": [2 / 3], "RF_positivity": [0.0], "anti_CCP": [0.0], "Year_diagnosis": [2010.4]}
    )
    return derive_paper_cox_covariates(imputed_row).to_dict(orient="records")[0]


# Gate 02 (G01-06): the fix rejects such values with an error, which is
# stricter than the original assertions (not coded as male / not coded as
# the reference group), so the tests now expect the error.

def test_fractional_sex_is_not_coded_as_male() -> None:
    with pytest.raises(ValueError, match="Sex"):
        audit_categorical_encoding()


def test_fractional_year_is_not_coded_as_reference_group() -> None:
    row = {"Sex": [1.0], "RF_positivity": [0.0], "anti_CCP": [0.0], "Year_diagnosis": [2010.4]}
    with pytest.raises(ValueError, match="Year_diagnosis"):
        derive_paper_cox_covariates(pd.DataFrame(row))


def test_diagnosis_year_after_last_category_is_rejected() -> None:
    # G01-09: 2025 matched no year indicator, i.e. the < 2006 reference group.
    row = {"Sex": [1.0], "RF_positivity": [0.0], "anti_CCP": [0.0], "Year_diagnosis": [2025.0]}
    with pytest.raises(ValueError, match="after 2024"):
        derive_paper_cox_covariates(pd.DataFrame(row))


def test_categorical_columns_cannot_be_imputed() -> None:
    from strata_fit_v6_meta_algo_py.imputation import require_imputable_columns

    with pytest.raises(ValueError, match="Sex"):
        require_imputable_columns(["DAS28", "Sex", "Year_diagnosis"])
    require_imputable_columns(["DAS28", "CRP", "HAQ", "Pat_global", "Ph_global", "Pain", "eq5d"])


# =============================================================================
# Section 3 - Federated Cox derivatives vs numerical derivatives
# =============================================================================
#
# The federated Cox model is stratified by node: each node is one stratum
# with its own baseline hazard, and the partial log-likelihood is the sum of
# the per-node Breslow log-likelihoods. At a fixed beta = 0.23, each of 3
# nodes returns its stratum's log-likelihood, score and information; the
# central step adds them. They must equal the independent stratified
# log-likelihood and its finite-difference derivatives.
#
# The Hessian tolerance is looser because the numerical second derivative
# is itself a nested finite difference (error ~1e-4 here).

def stratified_log_likelihood(beta: np.ndarray, nodes: List[pd.DataFrame]) -> float:
    """Independent reference: one Breslow partial likelihood per node, summed."""
    return float(sum(breslow_log_likelihood(beta, node) for node in nodes))


def node_derivatives(node_df: pd.DataFrame, beta: List[float]) -> Dict[str, Any]:
    with contextlib.redirect_stdout(io.StringIO()):
        return stratum_derivatives_handler(
            StratumDerivativesInput(time_col="time", outcome_col="event", expl_vars=["x"], beta=beta),
            context=MethodContext(method="audit", meta={"df": node_df}),
        )


def audit_derivatives() -> Dict[str, float]:
    data = make_survival_data()
    nodes = split_into_nodes(data, 3)
    beta = np.array([0.23])

    payloads = [node_derivatives(node_df, beta.tolist()) for node_df in nodes]
    loglik = sum(p["log_likelihood"] for p in payloads)
    gradient = sum(np.array(p["score"]) for p in payloads)
    hessian = -sum(np.array(p["information"]) for p in payloads)

    def loglik_ref(b: np.ndarray) -> np.ndarray:
        return np.array([stratified_log_likelihood(b, nodes)])

    gradient_ref = approx_derivative(loglik_ref, beta).reshape(-1)
    hessian_ref = approx_derivative(lambda b: approx_derivative(loglik_ref, b).reshape(-1), beta)
    return {
        "loglik_error": float(abs(loglik - loglik_ref(beta)[0])),
        "gradient_error": float(np.abs(gradient - gradient_ref).max()),
        "hessian_error": float(np.abs(hessian - hessian_ref).max()),
    }


def test_federated_derivatives_match_numerical_reference() -> None:
    errors = audit_derivatives()
    assert errors["loglik_error"] < 1e-10
    assert errors["gradient_error"] < 1e-6
    assert errors["hessian_error"] < 1e-2


# =============================================================================
# Section 4 - Federated Cox estimate vs reference (complete data)
# =============================================================================
#
#   pooled     - our workflow with ALL data in a single node (one stratum)
#                vs scipy BFGS on the independent unstratified likelihood
#   federated  - our workflow with the data split over 3 nodes (3 strata)
#                vs scipy BFGS on the independent stratified likelihood
# The two are different models, so their estimates differ (by design).

def audit_cox_complete() -> Dict[str, Any]:
    data = make_survival_data()
    nodes = split_into_nodes(data, 3)
    unstratified = minimize(lambda b: -breslow_log_likelihood(b, data), [0.0], method="BFGS", tol=1e-10)
    stratified = minimize(lambda b: -stratified_log_likelihood(b, nodes), [0.0], method="BFGS", tol=1e-10)
    pooled = fit_federated_cox([data])
    federated = fit_federated_cox(nodes)
    return {
        "reference_beta_unstratified": float(unstratified.x[0]),
        "reference_beta_stratified": float(stratified.x[0]),
        "pooled_beta": pooled["coefficients"][0]["coef"],
        "federated_beta": federated["coefficients"][0]["coef"],
        "converged": federated["converged"],
    }


def test_federated_cox_matches_reference() -> None:
    result = audit_cox_complete()
    assert result["converged"]
    assert result["pooled_beta"] == pytest.approx(result["reference_beta_unstratified"], abs=1e-4)
    assert result["federated_beta"] == pytest.approx(result["reference_beta_stratified"], abs=1e-4)


# =============================================================================
# Section 5 - Fit statistics computed at the returned beta (finding B3)
# =============================================================================
#
# Stop after ONE Newton step, i.e. a NON-converged run, so beta has clearly
# moved. Final statistics must be computed at the returned beta after ANY
# termination, converged or not. The reported AIC must be
#     -2 * loglik(returned beta) + 2 * p
# with loglik the stratified log-likelihood of the 3 nodes.

def audit_one_iteration() -> Dict[str, Any]:
    data = make_survival_data()
    nodes = split_into_nodes(data, 3)
    one_step = fit_federated_cox(nodes, max_iterations=1)
    beta = one_step["coefficients"][0]["coef"]
    n_params = 1
    return {
        "beta": beta,
        "reported_aic": one_step["aic"],
        "reference_aic_at_reported_beta": -2 * stratified_log_likelihood([beta], nodes) + 2 * n_params,
        "converged": one_step["converged"],
    }


def test_aic_is_evaluated_at_returned_beta() -> None:
    result = audit_one_iteration()
    assert result["reported_aic"] == pytest.approx(result["reference_aic_at_reported_beta"], rel=1e-6)


# =============================================================================
# Section 6 - One analysis population for every Cox quantity (finding B2)
# =============================================================================
#
# Set x to missing for ONE patient who has an event. That patient must not
# be counted as an event, because the likelihood uses complete cases only.

def audit_missing_covariate_events() -> Dict[str, int]:
    data = make_survival_data()
    first_event_row = data.index[data["event"] == 1][0]
    data.loc[first_event_row, "x"] = np.nan
    return {
        "events_counted": node_derivatives(data, [0.0])["n_events"],
        "complete_case_events": int(data.dropna(subset=["x"])["event"].sum()),
    }


def test_event_count_uses_complete_cases() -> None:
    result = audit_missing_covariate_events()
    assert result["events_counted"] == result["complete_case_events"]


# =============================================================================
# Section 7 - Small-node exclusion (finding F1): arithmetic vs. policy
# =============================================================================
#
# Same 90 patients, split 9 / 81. The node with 9 patients falls under the
# "minimum_events = 10" threshold (which actually counts ROWS, not events),
# so it is excluded from Cox. The coefficient then moves from the all-patient
# value (0.808) to 0.907 purely because of how the data are distributed.
#
# Two separate questions, deliberately tested separately:
#   (a) ARITHMETIC: with the SAME included patients, federated must equal
#       pooled. Holds today.
#   (b) POLICY: who is excluded, and is it reported? Exclusion is a
#       disclosure/eligibility decision, not a maths bug, so it is not an
#       xfail here. Note that switching to an EVENT threshold would not change
#       this case (9 patients can never have 10 events). With one stratum per
#       node, an excluded node's stratum is simply absent: the other strata
#       are unchanged, only its information is lost. The policy is tracked in
#       the plan, not asserted here.
#
# Splits keep each patient's row intact (one row per patient in Cox input).

def audit_small_node_partition() -> Dict[str, Any]:
    data = make_survival_data()
    small_node, large_node = data.iloc[:9], data.iloc[9:]
    all_patients = fit_federated_cox([data])
    included_only = fit_federated_cox([large_node])
    split = fit_federated_cox([small_node, large_node])
    return {
        "included": split["included_organizations"],
        "excluded": split["excluded_organizations"],
        "beta": split["coefficients"][0]["coef"],
        "pooled_beta": all_patients["coefficients"][0]["coef"],
        "pooled_beta_included_patients_only": included_only["coefficients"][0]["coef"],
    }


def test_federated_equals_pooled_on_same_included_patients() -> None:
    result = audit_small_node_partition()
    assert result["beta"] == pytest.approx(result["pooled_beta_included_patients_only"], abs=1e-5)


def test_small_node_exclusion_is_reported() -> None:
    result = audit_small_node_partition()
    assert result["excluded"] == [0]
    assert result["included"] == [1]


# =============================================================================
# Section 8 - What a node discloses per Cox round (finding P2 and residual risk)
# =============================================================================
#
# G01-P2 (before stratification): each node sent, per GLOBAL event time t,
# the risk-set sums agg1(t) = sum exp(x b) and agg2(t) = sum x exp(x b) over
# {T >= t}. Differencing two consecutive times isolated the patients who left
# the risk set in between; when that was one patient, their x was recovered
# exactly ((agg2(t_k) - agg2(t_k+1)) / (agg1(t_k) - agg1(t_k+1)) = x).
#
# Now each node sends ONE log-likelihood, score and information for its whole
# stratum, so there are no per-time values to difference: the message has the
# same size whatever the number of event times.
#
# This is not formal privacy. A stratum's (loglik, score, information) is an
# aggregate over its patients, but the node computes it at ANY beta it is
# sent, as often as asked (on Vantage6 any user allowed to create tasks can
# call the node method directly). For a stratum with ONE event, at beta = 0:
#     loglik(0) = -log(m),  m = number at risk at the event time,
# and at beta = k h (k = 1..m):
#     exp(-loglik(k h)) = sum_{i at risk} y_i^k,   y_i = exp(h (x_i - x_event)).
# These are power sums; Newton's identities turn them into the coefficients of
# the polynomial whose roots are the y_i. So m + 1 evaluations reveal every at-risk
# patient's covariate relative to the patient with the event. The small-node
# rule (more than 10 ROWS) does not prevent this. The test asserts the
# protective property, so it is a strict xfail: a known residual disclosure
# for the governance decision M-15 (e.g. a minimum number of events per
# stratum, a fixed number of rounds), not mitigated here.

def audit_node_message_size() -> Dict[str, Any]:
    data = make_survival_data()  # whole months: tied event times
    distinct = data.assign(time=data["time"] - np.random.default_rng(SEED).uniform(0.0, 0.5, len(data)))
    out: Dict[str, Any] = {}
    for label, frame in (("monthly", data), ("distinct", distinct)):
        message = node_derivatives(frame, [0.23])
        out[label] = {
            "distinct_event_times": int(frame.loc[frame["event"] == 1, "time"].nunique()),
            "keys": sorted(message),
            "numbers_sent": len(json.dumps(message).split(",")),
        }
    return out


def test_node_message_has_no_per_event_time_statistics() -> None:
    result = audit_node_message_size()
    assert result["monthly"]["distinct_event_times"] < result["distinct"]["distinct_event_times"]
    for label in ("monthly", "distinct"):
        assert result[label]["keys"] == ["information", "log_likelihood", "n_events", "n_observations", "score"]
        # n_observations, n_events, log_likelihood, score (p = 1), information (1 x 1)
        assert result[label]["numbers_sent"] == 5


def audit_repeated_evaluations() -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=11)
    node = pd.DataFrame(
        {
            "time": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0],
            "event": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            "x": x,
        }
    )
    at_risk = node["time"] >= 6.0
    m = int(round(math.exp(-node_derivatives(node, [0.0])["log_likelihood"])))
    h = 0.5
    power_sums = [math.exp(-node_derivatives(node, [k * h])["log_likelihood"]) for k in range(1, m + 1)]
    elementary = [1.0]
    for k in range(1, m + 1):
        elementary.append(sum((-1) ** (i - 1) * elementary[k - i] * power_sums[i - 1] for i in range(1, k + 1)) / k)
    roots = np.roots([(-1) ** k * e for k, e in enumerate(elementary)])
    return {
        "evaluations": m + 1,
        "at_risk": m,
        "recovered": sorted(float(v) for v in np.log(roots.real) / h),
        "true": sorted(float(v) for v in x[at_risk] - x[5]),
    }


@pytest.mark.xfail(strict=True, reason="Residual: repeated evaluations of a single-event stratum reveal covariates (M-15)")
def test_repeated_stratum_evaluations_do_not_reveal_individual_covariates() -> None:
    result = audit_repeated_evaluations()
    assert result["recovered"] != pytest.approx(result["true"], abs=1e-6)


# =============================================================================
# Report: `python tests/test_math_audit.py` prints all raw numbers as JSON
# =============================================================================

def build_report() -> Dict[str, Any]:
    return {
        "all_missing_patient": audit_mean_imputation(MEAN_CASES["all_missing_patient"]),
        "partial_missing": audit_mean_imputation(MEAN_CASES["partial_missing"]),
        "categorical": [audit_categorical_encoding()],
        "derivatives": audit_derivatives(),
        "cox_complete": audit_cox_complete(),
        "one_iteration": audit_one_iteration(),
        "missing_cox": audit_missing_covariate_events(),
        "small_node_partition": audit_small_node_partition(),
        "node_message_size": audit_node_message_size(),
        "repeated_evaluations": audit_repeated_evaluations(),
    }


if __name__ == "__main__":
    print(json.dumps(build_report(), indent=2))
