ARG PYTHON_IMAGE=python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e
FROM ${PYTHON_IMAGE} AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
ARG AOLAB_INCLUDE_PROVIDER_VAULT=0
COPY ci/api-requirements.txt ./api-requirements.txt
COPY ci/provider-requirements.txt ./provider-requirements.txt
RUN --mount=type=secret,id=pip_ca \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi \
    && python -m venv /opt/aolab \
    && /opt/aolab/bin/python -m pip install --no-cache-dir --only-binary=:all: \
        --require-hashes -r api-requirements.txt \
    && if [ "$AOLAB_INCLUDE_PROVIDER_VAULT" = 1 ]; then \
        /opt/aolab/bin/python -m pip install --no-cache-dir --only-binary=:all: \
            --require-hashes -r provider-requirements.txt; \
    fi

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src/ ./src/
RUN /opt/aolab/bin/python -m pip install --no-cache-dir --no-deps \
        --no-build-isolation . \
    && /opt/aolab/bin/python -m pip check

FROM ${PYTHON_IMAGE}

ENV PATH=/opt/aolab/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

RUN groupadd --system --gid 10001 aolab \
    && useradd --uid 10001 --gid aolab --no-create-home \
        --home-dir /data --shell /usr/sbin/nologin aolab \
    && install -d -o aolab -g aolab -m 0700 /data
COPY --from=build /opt/aolab /opt/aolab

WORKDIR /data
USER aolab
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s --start-period=5s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]

ENTRYPOINT ["python", "-m", "agent_optimizer_lab.service.example"]
CMD ["--state", "/data/aolab.sqlite3", "serve", "--host", "0.0.0.0", "--port", "8000"]
