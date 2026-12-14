"""Federated imputation vs independent pooled calculations (Gate 02, 2C).

Reference: the pooled data in one frame, computed with numpy only.
Tolerance (fixed before comparison): 1e-12 absolute for means.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strata_fit_v6_meta_algo_py.imputation import MeanImputer

SEED = 20261212
COLUMNS = ["DAS28", "CRP", "HAQ"]


def heterogeneous_nodes() -> list[pd.DataFrame]:
    """Three centres with different sizes, levels and missingness (patients
    with several visits), so visit-weighting and node-weighting errors show."""
    rng = np.random.default_rng(SEED)
    nodes = []
    for n_patients, level, p_missing in ((5, 2.0, 0.1), (40, 4.0, 0.5), (12, 6.0, 0.8)):
        visits = rng.integers(1, 6, n_patients)
        pat = np.repeat(np.arange(n_patients), visits)
        frame = pd.DataFrame({"pat_ID": pat})
        for k, column in enumerate(COLUMNS):
            values = level + k + rng.normal(0, 1, len(pat))
            values[rng.random(len(pat)) < p_missing] = np.nan
            frame[column] = values
        nodes.append(frame)
    return nodes


def test_federated_mean_equals_pooled_observed_mean() -> None:
    nodes = heterogeneous_nodes()
    imputer = MeanImputer()
    payloads = [imputer.compute(node, COLUMNS) for node in nodes]
    means = imputer.aggregate(payloads, COLUMNS)
    pooled = pd.concat(nodes)
    for column in COLUMNS:
        expected = float(np.nanmean(pooled[column].to_numpy()))
        assert means[column][0] == pytest.approx(expected, abs=1e-12)


def test_payload_has_no_patient_level_data() -> None:
    payload = MeanImputer().compute(heterogeneous_nodes()[1], COLUMNS)
    assert set(payload) == {"sum", "count"}
    assert all(set(statistic) == set(COLUMNS) for statistic in payload.values())


def test_imputation_keeps_observed_values_and_fills_the_pooled_mean() -> None:
    nodes = heterogeneous_nodes()
    imputer = MeanImputer()
    means = imputer.aggregate([imputer.compute(node, COLUMNS) for node in nodes], COLUMNS)
    pooled = pd.concat(nodes)
    for node in nodes:
        imputed = pd.DataFrame(imputer.impute(node.copy(), means))
        for column in COLUMNS:
            observed = node[column].notna()
            assert imputed.loc[observed, column].equals(node.loc[observed, column])
            assert np.allclose(imputed.loc[~observed, column], np.nanmean(pooled[column]), atol=1e-12, rtol=0)


def test_column_without_observed_values_stays_missing() -> None:
    nodes = [frame.assign(CRP=np.nan) for frame in heterogeneous_nodes()]
    imputer = MeanImputer()
    means = imputer.aggregate([imputer.compute(node, COLUMNS) for node in nodes], COLUMNS)
    assert np.isnan(means["CRP"][0])
    imputed = pd.DataFrame(imputer.impute(nodes[0].copy(), means))
    assert imputed["CRP"].isna().all()


@pytest.mark.parametrize("strategy", ["median", "constant"])
def test_removed_strategies_are_rejected(strategy: str) -> None:
    """Median (patient-level payload, median of patient medians is not the
    pooled median) and constant (fills every missing value with 0) were
    removed; a request for them must fail, not fall back."""
    from strata_fit_v6_meta_algo_py.methods import _coerce_strategy

    with pytest.raises(ValueError):
        _coerce_strategy(strategy)


def test_mice_rejects_a_column_without_observed_values() -> None:
    from strata_fit_v6_meta_algo_py.imputation import MiceImputer, fit_mice_model

    nodes = [frame.assign(CRP=np.nan) for frame in heterogeneous_nodes()]
    imputer = MiceImputer()
    with pytest.raises(ValueError, match="CRP"):
        fit_mice_model(
            lambda state: [imputer.compute(node, COLUMNS, global_state=state) for node in nodes],
            columns=COLUMNS,
            max_iter=1,
        )
