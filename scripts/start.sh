#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

export LOCAL_UID="${LOCAL_UID:-$(id -u)}"
export LOCAL_GID="${LOCAL_GID:-$(id -g)}"

COMPOSE=(docker compose -f compose.portable.yaml)

echo "--- STEP 1: ARTIFACT SETUP ---"

if [ "$#" -gt 0 ]; then
    python3 -m src.setup_artifacts "$1"
fi

sha256sum -c artifacts/SHA256SUMS

mkdir -p docker-state-portable

echo "--- STEP 2: BUILD IMAGE ---"

"${COMPOSE[@]}" build api

echo "--- STEP 3: START MLFLOW ---"

"${COMPOSE[@]}" up -d \
    --wait --wait-timeout 180 mlflow

echo "--- STEP 4: BOOTSTRAP REGISTRY ---"

"${COMPOSE[@]}" run --rm --no-deps api \
    python -m src.bootstrap_registry

echo "--- STEP 5: START API ---"

"${COMPOSE[@]}" up -d \
    --wait --wait-timeout 180 api

"${COMPOSE[@]}" ps

echo "--- SYSTEM STARTUP: SUCCESS ---"
