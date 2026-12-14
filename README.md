# strata-fit-v6-meta-algo-py

Standalone STRATA-FIT v6 meta-algorithm container for federated imputation and final-model orchestration.

Data validation is not part of this algorithm. Each node's dataset is validated
against the STRATA-FIT data schema by the STRATA-FIT data validator
(`strata-fit-data-schema`: `datavalgen` locally, task method `validate_data`
federated) before an analysis is run. The meta-algorithm only checks the inputs
its own calculations need and fails with a clear error otherwise.

Intended workflow:

1. The data steward validates the node dataset locally with `datavalgen`
   (STRATA-FIT plugin from `strata-fit-data-schema`).
2. The researcher runs the federated validator task (`validate_data`) on the
   same collaboration, organisations and database label, and proceeds only if
   every node passed.
3. The researcher runs this meta-algorithm on the same, unchanged files.

The inputs `run_validation` and `model_name` and the output `validation` were
removed. `run_validation=True` fails with a clear error, because the federated
runtime silently drops unknown task arguments. Callers such as the dashboard
must stop sending `run_validation`, run `validate_data` as a separate task and
show its result there (not implemented here).

## Runtime

- Base image: `python:3.11-slim`
- Container entrypoint: `python -m strata_fit_v6_meta_algo_py.container`
- Runtime contract: `RUN_CONTEXT_FILE`
- Public task method: `main`

This repo no longer depends on `vantage6-algorithm-tools` or Harbor `algorithm-base`. The package embeds its own `run_context` dispatcher, proxy client, JSON output helpers, and local in-process runner.

## Install

```bash
.venv/bin/python -m pip install -e .[dev]
```

The project keeps git and tarball dependencies commit-pinned. In CI and container builds we install conflict-prone dependencies with `--no-deps`, then add the explicit runtime transitive packages we actually need.

## Example Task Input

```python
input_ = {
    "method": "main",
    "kwargs": {
        "columns": ["DAS28", "CRP", "HAQ"],
        "imputation_strategy": "mean",
        "final_model": "sklearn_linear",
        "final_model_config": {
            "predictors": ["Age_diagnosis", "DAS28", "CRP"],
            "outcome": "RF_positivity",
            "n_local_iterations": 50,
            "model_kwargs": {"solver": "lbfgs"},
        },
    },
}
```

For raw STRATA-FIT survival flows:

```python
cox_config = {
    "time_col": "time",
    "outcome_col": "event",
    "expl_vars": ["Age_diagnosis", "DAS28", "CRP", "HAQ", "RF_positivity"],
    "max_iterations": 10,
    "tolerance": 1e-6,
    "preprocess_raw_data": True,
}

km_config = {
    "preprocess_raw_data": True,
}
```

## Local Development

Pure-Python local execution is available through `run_local_meta_algorithm(...)`. The in-process client preserves the same task fan-out contract used in federated execution, including the partial method names:

- `imputation_compute_partial`
- `impute_and_train_sklearn_linear`
- `cox_stratum_derivatives_imputed` (centre-stratified Cox, one stratum per node; see `docs/cox-stratified.md`)
- `km_get_unique_event_times_imputed`
- `km_get_event_table_imputed`

Focused verification:

```bash
.venv/bin/python -m pytest \
  tests/test_d2t_preprocessing.py \
  tests/test_runtime.py \
  tests/test_local_runtime.py \
  tests/test_meta_mock_client.py \
  tests/test_mock_pipeline.py -q
```

## MICE imputation

`imputation_strategy="mice"` runs federated, deterministic MICE (pooled OLS per
feature). It follows sklearn's `IterativeImputer(imputation_order="ascending")`:

- **Round 0:** each node sends per-column sums and counts. The central step computes the
  global means (initial fill) and the visiting order (fewest missing values first).
- **Then, for each of `imputation_max_iter` iterations (default 5), for each column:** each
  node rebuilds its working matrix by replaying every regression fitted so far, then sends
  X'X and X'y for that column. The central step solves one pooled OLS regression and
  appends it to `estimate_sequence`. As in sklearn's `LinearRegression`, the slopes are
  solved on the centred system, and singular values below 1e-6 × the largest are treated as
  zero (minimum-norm solution, e.g. a predictor that is constant on the fitted rows gets
  coefficient 0). See `MiceImputer.solve_pooled_ols`.
- **Imputation:** downstream steps replay the full `estimate_sequence` once.

This is `1 + imputation_max_iter × len(columns)` partial rounds. Only sufficient statistics
and coefficients leave a node. The implementation is copied from
`strata-fit-v6-imputation-py` (`MiceImputer`, see `IMPUTATION_CHANGES.md`).

```python
"imputation_strategy": "mice",
"imputation_max_iter": 5,
```

### Federated vs. local MICE comparison script

Ported from `strata-fit-v6-imputation-py` (Josef Baliko). Sites can use it to test the
federated imputation on their own data. Nothing leaves the machine.

The script hides 20% of your observed values, imputes them, and compares the errors with
the true values. It does this for local sklearn MICE (pooled) and for the federated MICE,
with your data split into simulated sites inside one process. If
`strata-fit-v6-imputation-py` is installed, its federated MICE is reported as well.

```bash
python tests/compare_fed_vs_local_mice.py \
  --csv path/to/your_data.csv \
  --cols DAS28 CRP ESR SJC28 TJC28 \
  --aux Age_diagnosis Sex \
  --n-sites 3 --max-iter 5 --group-col pat_ID --reps 5 [--diagnose]
```

- `--cols`: numeric columns to impute and score.
- `--aux`: predictor-only columns. Every method uses them, but they are never masked or scored.
- `--n-sites`: number of simulated sites (at least 3).
- `--max-iter`: number of iterations, for both the federated and the local method.
- `--reps`: number of runs. The report shows the mean.
- `--group-col`: keeps all rows of one patient in the same simulated site (or use a centre column).
- `--diagnose`: adds a column profile, collinearity, coefficients and an iteration sweep.
- `--out-dir`: where the summary CSVs and `report.txt` go (default `fed_vs_local_out/`).
  These are aggregate statistics only.

Interpreting the output (all nRMSE values are the error on the hidden cells divided by
the column's SD; lower is better):

| Line | How to read it |
|---|---|
| mean baseline | Reference point, about 1.0. Any real imputer should score clearly below it. |
| local sklearn (BR / OLS) | Best case: sklearn MICE on the pooled data. |
| federated meta-algo | This repo. It should match local OLS (100 % recovered). |
| federated standalone | `strata-fit-v6-imputation-py`. Shows n/a if that repo is not installed. |
| distance to local MICE | 0 means the imputed values are identical to local OLS MICE. |
| split invariance | Must be about 0. Otherwise the result depends on how the data is split, and the federation is wrong. |

## Validation Harness

Validation artifacts are written under `ARTIFACTS/validation/`; security artifacts are written under `ARTIFACTS/security/`.

- `scripts/ci/clean_env_validate.sh`
  Fresh venv, deterministic install order, import checks, focused pytest lane.
- `scripts/ci/stress_matrix.py`
  Local STRATA-FIT RA scenario matrix without infrastructure. Scenario artifacts are written to `ARTIFACTS/validation/meta_stress/`.
- `scripts/ci/security_scan.sh`
  Lightweight dependency/static/image scan. It fails only on obvious static surface regressions, high-confidence Bandit highs, or fixable high/critical image findings.
- `scripts/ci/run_infra_lane.sh`
  `v6-infrastructure-sh` validation lane. By default it runs the amd64 signoff baseline:
  - `dashboard_full_baseline`
  Set `V6_INFRA_PROFILE=full` to expand back to:
  - `site_heterogeneity_5n`
  - `fanout_8n_km`
  - `fanout_8n_cox`
- `scripts/ci/run_full_validation.sh`
  Runs all lanes and writes `report.json` plus `report.md`.

The GitHub `validation-baseline` workflow job stays disabled for now. Use the
manual validation scripts below until the full lane is stable enough to turn
back on in CI.

The stress matrix includes RA dashboard-style analyses for D2T survival, patient-reported burden, inflammation signal, treatment history, site heterogeneity, fan-out, high missingness, low-event edges, null-signal controls, and a small MICE smoke. The D2T gate verifies that events require all three operational criteria together: treatment history/duration, inflammatory activity, and patient/physician burden.

Both `clean_env_validate.sh` and `run_infra_lane.sh` bootstrap their own disposable `/tmp` virtual environments so they do not mutate a working repo environment.
`run_full_validation.sh` now bootstraps one validated Python environment for
the non-Docker lanes as well, so `stress_matrix.py` and the report step do not
depend on the host `python3` package set.
The bootstrap helpers auto-select a runnable Python `>=3.10` when the shell's
default `python3` is older than the project requires.

Manual validation quick start:

```bash
scripts/ci/run_full_validation.sh
```

Manual validation with an explicit scratch environment:

```bash
V6_VALIDATION_ENV_DIR=/tmp/strata-meta-validation-dev \
scripts/ci/run_full_validation.sh
```

## Infrastructure Smoke

The infra lane uses the external harness repo at `../v6-infrastructure-sh` by default and treats amd64 CI as the authoritative signoff environment.

Before the quick start:

- clone or update `v6-infrastructure-sh` locally
- if that repo is not checked out at `../v6-infrastructure-sh`, set `INFRA_DIR` explicitly
- ensure Docker is running
- ensure `PYTHON_BIN` points to a usable interpreter when you are not using the CI scripts; if it lacks the smoke dependencies, the wrapper bootstraps a disposable `/tmp` env
- runtime: official Vantage6 4.16.0 images (`ghcr.io/vantage6/infrastructure/{server,node}`, digest-pinned in `tests/infra/config.env`) with the harness `runtime/v6-4.16.0` branch; the harness CLI runs in its own Python 3.13 venv (`V6_INFRA_PYTHON`), the algorithm and test driver stay on Python 3.11. The former 4.14.0 / `4.14.0-rc8` MDW images are historical and must not be used

Example setup when the harness lives elsewhere:

```bash
git clone https://github.com/mdw-nl/v6-infrastructure-sh.git /path/to/v6-infrastructure-sh
git -C /path/to/v6-infrastructure-sh checkout 3133deb74a30fe34617d69d94628bbff38c71869
INFRA_DIR=/path/to/v6-infrastructure-sh \
PYTHON_BIN=/path/to/venv/bin/python \
tests/infra/run_local_infra_smoke.sh
```

Quick start:

```bash
tests/infra/run_local_infra_smoke.sh
```

Useful overrides:

```bash
INFRA_DIR=/path/to/v6-infrastructure-sh \
PYTHON_BIN=/path/to/venv/bin/python \
V6_SCENARIO_NAME=site_heterogeneity_5n \
V6_LOCAL_REGISTRY_PORT=5001 \
V6_INFRA_PROFILE=full \
V6_MIRROR_INFRA_IMAGES=true \
DOCKER_REGISTRY=localhost:5001/v6infra \
V6_ALGO_TAG=dev \
tests/infra/run_local_infra_smoke.sh
```

If infra tasks fail, inspect the master org node container first; that is the fastest place to see the real Python traceback from the algorithm process.

The local smoke wrapper prints advisory warnings when your local harness commit or Vantage6/image versions differ from the originally tested baseline, but it does not block the run.
If the selected interpreter is too bare for the smoke scripts, the wrapper bootstraps a disposable `/tmp` env before generating synthetic data.
The wrapper now seeds local `localhost:<port>/v6infra` tags from any matching cached `server-lite` / `node-lite` / `ui` images before attempting a remote pull, which avoids unnecessary GHCR auth failures during local repro.
If the locally available Vantage6 infra images are amd64-only, the harness now auto-installs `qemu-x86_64` binfmt when needed and then retries with `DOCKER_DEFAULT_PLATFORM=linux/amd64`. Set `V6_AUTO_INSTALL_BINFMT=false` to opt out if you prefer to manage emulation yourself.

On arm64 developer machines, local infra should be considered best-effort only. The published `server-lite` and `node-lite` images are signoff-tested on amd64 CI.
