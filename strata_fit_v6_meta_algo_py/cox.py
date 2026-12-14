"""Centre-stratified Cox proportional-hazards model: the node-side computation.

Model (Breslow ties). Every stratum s has its own, unspecified baseline
hazard; all strata share the coefficients beta:

    h(t | x, s) = h0_s(t) * exp(x' beta)

The partial likelihood compares a patient who has an event only with the
patients of the SAME stratum who are still at risk. It is therefore a sum of
per-stratum terms, and so are its derivatives:

    loglik(beta) = sum_s loglik_s(beta)
    score(beta)  = sum_s score_s(beta)            (gradient)
    info(beta)   = sum_s info_s(beta)             (minus the Hessian)

STRATUM = NODE. Each node is one data provider, assumed to hold exactly one
centre, and its whole analysis population is one stratum. A node computes
(loglik, score, info) of its stratum at the beta chosen by the central step,
and the central step adds the node results and takes a Newton step. No
per-event-time quantities leave the node. See docs/cox-stratified.md for the
derivation and for what happens when a node holds several centres.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from pydantic import BaseModel, Field
from v6_federated_core import MethodContext

from .log import info, warn


class StratumDerivativesInput(BaseModel):
    time_col: str
    outcome_col: str
    expl_vars: List[str] = Field(min_length=1)
    beta: List[float]
    minimum_events: int = 10


def _get_dataframe(context: MethodContext) -> pd.DataFrame:
    df = context.meta.get("df")
    if df is None:
        raise RuntimeError("Method context is missing the dataframe")
    return df


def analysis_rows(df: pd.DataFrame, time_col: str, outcome_col: str, expl_vars: List[str]) -> pd.DataFrame:
    """The Cox analysis population on this node.

    Rows with a time, an outcome and every covariate (complete cases, as R's
    default ``na.omit``). The event count, the log-likelihood and its
    derivatives are all computed from exactly these rows.
    """
    return df.dropna(subset=[time_col, outcome_col, *expl_vars])


def stratum_derivatives(
    time: np.ndarray, event: np.ndarray, X: np.ndarray, beta: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Breslow partial log-likelihood, score and information of ONE stratum.

    With tau_j the distinct event times of the stratum, d_j the number of
    events at tau_j and the risk set R_j = {i : time_i >= tau_j}:

        S0_j = sum_{i in R_j} w_i,   S1_j = sum_{i in R_j} w_i x_i,   w_i = exp(x_i' beta)
        xbar_j = S1_j / S0_j                      (risk-set mean of x)

        loglik = sum_{events} x_i' beta  -  sum_j d_j log S0_j
        score  = sum_{events} x_i        -  sum_j d_j xbar_j
        info   = sum_j d_j [ S2_j / S0_j - xbar_j xbar_j' ],  S2_j = sum_{i in R_j} w_i x_i x_i'

    The first part of ``info`` is evaluated per patient instead of per event
    time (same sum, regrouped), which avoids storing S2_j:

        sum_j d_j S2_j / S0_j = sum_i w_i H_i x_i x_i',   H_i = sum_{j: tau_j <= time_i} d_j / S0_j

    X is centred on the stratum mean first. A shift that is common to the
    whole stratum cancels exactly from loglik, score and info (it multiplies
    every w_i by the same factor); centring only improves floating-point
    accuracy, as in R ``coxph``. A stratum without events contributes zeros.
    """
    n_covariates = X.shape[1]
    is_event = event == 1
    if not is_event.any():
        return 0.0, np.zeros(n_covariates), np.zeros((n_covariates, n_covariates))

    X = X - X.mean(axis=0)
    eta = X @ beta
    w = np.exp(eta)

    event_times, d = np.unique(time[is_event], return_counts=True)
    order = np.argsort(time, kind="stable")
    sorted_time = time[order]
    # Suffix sums over rows sorted by time: entry k sums rows k, k+1, ... (time >= sorted_time[k]).
    S0_suffix = np.cumsum(w[order][::-1])[::-1]
    S1_suffix = np.cumsum((w[:, None] * X)[order][::-1], axis=0)[::-1]
    first_at_risk = np.searchsorted(sorted_time, event_times, side="left")
    S0 = S0_suffix[first_at_risk]
    xbar = S1_suffix[first_at_risk] / S0[:, None]

    loglik = float(eta[is_event].sum() - d @ np.log(S0))
    score = X[is_event].sum(axis=0) - d @ xbar
    cumulative = np.concatenate([[0.0], np.cumsum(d / S0)])
    H = cumulative[np.searchsorted(event_times, time, side="right")]
    information = (X * (w * H)[:, None]).T @ X - (xbar * d[:, None]).T @ xbar
    return loglik, score, information


ALIASING_TOLERANCE = 1e-9


def find_non_estimable_terms(information: np.ndarray) -> List[int]:
    """Return the indices of Cox terms that cannot be estimated.

    ``information`` is the summed (over strata) information matrix, minus
    the Hessian of the partial log-likelihood. Terms are examined in order,
    as R ``coxph`` does: a term is non-estimable when the information left
    after removing what the earlier estimable terms explain (the
    Schur-complement pivot) is zero relative to its own information. This
    covers a constant covariate, an exact linear combination of other
    covariates, category dummies whose reference group is empty, and, under
    stratification, a covariate that is constant within every stratum (for
    example a centre-level characteristic): it varies only between strata,
    and between-stratum contrasts do not enter the stratified likelihood.

    The check is exact at any beta: v' I(beta) v is a positively weighted sum,
    over event times, of the risk-set variance of v'x, so it is zero exactly
    when v'x is constant within every risk set, whatever beta is.
    """
    estimable: List[int] = []
    aliased: List[int] = []
    for k in range(information.shape[0]):
        own = float(information[k, k])
        if own > 0.0 and estimable:
            cross = information[np.ix_(estimable, [k])]
            explained = float((cross.T @ np.linalg.solve(information[np.ix_(estimable, estimable)], cross)).item())
            remaining = own - explained
        else:
            remaining = own
        if own <= 0.0 or remaining <= ALIASING_TOLERANCE * own:
            aliased.append(k)
        else:
            estimable.append(k)
    return aliased


def stratum_derivatives_handler(
    data: StratumDerivativesInput,
    context: Optional[MethodContext] = None,
) -> Dict[str, Any]:
    """This node's stratum: sizes, and loglik, score and information at ``beta``.

    The small-node rule is unchanged (decision M-10): a node with at most
    ``minimum_events`` analysable ROWS (not events) reports itself and sends
    nothing else.
    """
    if context is None:
        raise RuntimeError("Method context is required for stratum_derivatives")

    df = analysis_rows(_get_dataframe(context), data.time_col, data.outcome_col, data.expl_vars)
    if len(df.index) <= int(data.minimum_events):
        org_id = getattr(context.meta.get("client"), "organization_id", -1)
        warn("Sub-task skipped because the number of samples is too small")
        return {"n_threshold_not_met": int(org_id)}

    info("Computing the stratum partial log-likelihood and its derivatives")
    event = df[data.outcome_col].to_numpy(dtype=float)
    loglik, score, information = stratum_derivatives(
        time=df[data.time_col].to_numpy(dtype=float),
        event=event,
        X=df[data.expl_vars].to_numpy(dtype=float),
        beta=np.asarray(data.beta, dtype=float),
    )
    return {
        "n_observations": int(len(df.index)),
        "n_events": int((event == 1).sum()),
        "log_likelihood": loglik,
        "score": score.tolist(),
        "information": information.tolist(),
    }
