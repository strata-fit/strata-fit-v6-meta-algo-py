"""The Vantage6 entry points in partial.py must accept every input the method contract defines.

On Vantage6 a node method is called through partial.py, whose explicit
signatures (and run_context named_arguments) drop or reject any other
argument. The in-process client calls the registered handlers directly, so a
contract field missing from partial.py passes every in-process test and only
fails on Vantage6. This happened after G01-04 (expl_vars, time_col and
outcome_col added to the Cox node contracts): the survival bundle crashed on
all nodes at the first Cox step (evidence/g02/results/infra).
"""

import inspect

import pytest

from strata_fit_v6_meta_algo_py import partial
from strata_fit_v6_meta_algo_py.methods import METHOD_REGISTRY

NODE_METHODS = [name for name in METHOD_REGISTRY.names() if name != "main"]


@pytest.mark.parametrize("method", NODE_METHODS)
def test_vantage6_entry_points_accept_every_contract_field(method):
    contract_fields = set(METHOD_REGISTRY.get(method).input_model.model_fields)
    for wrapper in (getattr(partial, method), getattr(partial, f"{method}_frame")):
        accepted = set(inspect.signature(wrapper).parameters)
        missing = contract_fields - accepted
        assert not missing, f"{wrapper.__name__} does not accept contract fields {sorted(missing)}"
