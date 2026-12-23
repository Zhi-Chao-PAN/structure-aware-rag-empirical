FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
COPY config/ config/

ARG PROFILE=offline
RUN case "$PROFILE" in \
        offline) package='.' ;; \
        experiment) package='.[experiment]' ;; \
        *) echo "PROFILE must be offline or experiment" >&2; exit 2 ;; \
    esac && python -m pip install --no-cache-dir "$package" && python -m pip check

RUN useradd --create-home appuser && mkdir /workspace && chown appuser /workspace
WORKDIR /workspace
USER appuser
RUN structure-rag demo --json > /dev/null && structure-rag audit --json > /dev/null
ENTRYPOINT ["structure-rag"]
CMD ["--help"]
