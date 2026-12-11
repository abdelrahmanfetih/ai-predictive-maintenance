FROM python:3.12.12-slim
LABEL org.opencontainers.image.source="https://github.com/abdelrahmanfetih/ai-predictive-maintenance"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock.txt /app/

RUN grep -v '^torch==' requirements.lock.txt > /tmp/requirements-pypi.txt \
    && python -m pip install --no-deps -r /tmp/requirements-pypi.txt \
    && python -m pip install --no-deps \
       --index-url https://download.pytorch.org/whl/cpu \
       torch==2.15.0+cpu \
    && python -m pip check

RUN useradd --create-home --uid 10001 appuser

COPY --chown=appuser:appuser src/ /app/src/
COPY --chown=appuser:appuser api/ /app/api/
COPY --chown=appuser:appuser tests/ /app/tests/

RUN chown appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
