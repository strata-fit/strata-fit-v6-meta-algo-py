FROM python:3.11-slim

WORKDIR /app
COPY . /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install the runtime dependencies the meta-algorithm imports directly.
# Scientific package versions are fixed by constraints.txt (Gate 01 reference environment).
RUN pip install --no-cache-dir -c constraints.txt \
    dynaconf \
    numpy \
    pandas \
    pydantic \
    PyJWT \
    requests \
    scikit-learn \
    scipy

# Install pinned algorithm dependencies without
# re-resolving/transitively drifting already pinned runtime dependencies.
ARG STRATA_FIT_DATA_VALIDATOR_PACKAGE_SPEC="strata-fit-v6-data-validator-py @ https://github.com/strata-fit/strata-fit-data-schema/archive/c77d319b6539bdc48314738981b5bde478d2bacd.tar.gz"
ARG V6_FEDERATED_CORE_PACKAGE_SPEC="v6-federated-algo-core-py @ https://github.com/mdw-nl/v6-federated-algo-core-v6/archive/c29dd63f40c6e3997a0865cb0cbc81dd9ce02a60.tar.gz"
RUN pip install --no-cache-dir --no-deps \
    "$STRATA_FIT_DATA_VALIDATOR_PACKAGE_SPEC"
RUN pip install --no-cache-dir --no-deps \
    "$V6_FEDERATED_CORE_PACKAGE_SPEC"

# Install this algorithm package without re-resolving transitive dependencies.
RUN pip install --no-cache-dir --no-deps .

# Runtime config
ENV PKG_NAME="strata_fit_v6_meta_algo_py"

CMD ["python", "-m", "strata_fit_v6_meta_algo_py.container"]
