"""Undefined results are reported as undefined (None), never as 0 (G01-02).

Expected values are calculated by hand in the comments.
"""

from __future__ import annotations

import pytest

from strata_fit_v6_meta_algo_py.methods import _km_cumulative_incidence_at_horizon


def test_km_incidence_at_horizon_by_hand() -> None:
    # 3 patients: events at 6 and 12 months, one censored at 24.
    # S(12) = (1 - 1/3) * (1 - 1/2) = 1/3, so cumulative incidence 2/3.
    events, incidence = _km_cumulative_incidence_at_horizon({6.0: 1, 12.0: 1}, {24.0: 1}, 3, 12)
    assert events == 2
    assert incidence == pytest.approx(2 / 3, abs=1e-15)


def test_km_incidence_beyond_follow_up_is_undefined() -> None:
    # Last observed time 24 months: the KM curve says nothing about 60 months.
    events, incidence = _km_cumulative_incidence_at_horizon({6.0: 1, 12.0: 1}, {24.0: 1}, 3, 60)
    assert events == 2
    assert incidence is None


def test_km_incidence_of_an_empty_group_is_undefined() -> None:
    assert _km_cumulative_incidence_at_horizon({}, {}, 0, 12) == (0, None)
