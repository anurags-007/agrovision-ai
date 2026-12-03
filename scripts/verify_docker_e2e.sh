#!/usr/bin/env bash
set -euo pipefail

KEEP_UP="${1:-}"

echo "=== [1/4] Checking Docker CLI & Daemon ==="
docker info >/dev/null

echo "=== [2/4] Validating and booting Docker Compose stack ==="
docker compose config --quiet
docker compose up --build -d

cleanup() {
  if [[ "$KEEP_UP" != "--keep-up" ]]; then
    docker compose down
  fi
}
trap cleanup EXIT

echo "=== [3/4] Polling https://localhost/api/health ==="
for _ in $(seq 1 30); do
  if BODY="$(curl -skf https://localhost/api/health)"; then
    echo "$BODY"
    if echo "$BODY" | grep -q '"database":"ok"' && echo "$BODY" | grep -q '"redis":"ok"' && echo "$BODY" | grep -q '"storage":"ok"'; then
      break
    fi
  fi
  sleep 3
done

echo "=== [4/4] Running Pytest inside Docker backend ==="
docker compose exec -T backend pytest -v
echo "Docker E2E Verification PASSED!"
