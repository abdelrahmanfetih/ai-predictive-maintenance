#!/usr/bin/env bash
set -euo pipefail
umask 077

PROJECT_DIR="/home/fetih/ai-predictive-maintenance"

: "${IMAGE_REF:?Missing image reference}"
: "${GHCR_TOKEN:?Missing registry token}"

if [[ ! "$IMAGE_REF" =~ ^ghcr\.io/abdelrahmanfetih/ai-predictive-maintenance@sha256:[a-f0-9]{64}$ ]]; then
    echo "Invalid image reference"
    exit 1
fi

cd "$PROJECT_DIR"

exec 9>/var/lock/ai-maintenance-deploy.lock
flock -n 9 || exit 1

unset APP_IMAGE

COMPOSE=(docker compose -f compose.portable.yaml)

sha256sum -c artifacts/SHA256SUMS

PREVIOUS_IMAGE=$(sed -n 's/^APP_IMAGE=//p' .env)
docker image inspect "$PREVIOUS_IMAGE" >/dev/null

TEMP_DIR=$(mktemp -d)
trap 'rm -rf "$TEMP_DIR"' EXIT

cp -p .env "$TEMP_DIR/previous.env"

echo "--- PULL NEW IMAGE ---"

export DOCKER_CONFIG="$TEMP_DIR/docker"
mkdir -p "$DOCKER_CONFIG"

printf '%s' "$GHCR_TOKEN" | docker login ghcr.io \
    -u abdelrahmanfetih --password-stdin

unset GHCR_TOKEN

docker pull "$IMAGE_REF"
docker logout ghcr.io
unset DOCKER_CONFIG

start_and_test() {
    "${COMPOSE[@]}" up -d \
        --no-build --pull never \
        --wait --wait-timeout 180 &&
    "${COMPOSE[@]}" exec -T api \
        env RUN_API_TESTS=1 \
        python -m pytest tests/ -q \
        -p no:cacheprovider \
        -W error::sklearn.exceptions.InconsistentVersionWarning
}

echo "--- DEPLOY NEW VERSION ---"

sed -i "s|^APP_IMAGE=.*|APP_IMAGE=$IMAGE_REF|" .env

if start_and_test; then
    echo "DEPLOYMENT: SUCCESS"
else
    echo "DEPLOYMENT: FAILED"
    echo "--- ROLLBACK ---"

    cp -p "$TEMP_DIR/previous.env" .env

    if start_and_test; then
        echo "ROLLBACK: SUCCESS"
    else
        echo "ROLLBACK: FAILED"
    fi

    exit 1
fi
