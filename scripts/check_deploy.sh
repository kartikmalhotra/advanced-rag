#!/usr/bin/env bash
set -euo pipefail

rag_project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$rag_project_dir"

PYTHONPYCACHEPREFIX=/tmp/advanced-rag-pycache python3 -m compileall -q rag evals
bash -n scripts/backup.sh scripts/restore.sh docker-entrypoint.sh scripts/check_deploy.sh
echo "Python and shell syntax checks passed."

if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
  echo "Docker Compose v2 is required. Install or start Docker Desktop, then rerun this check." >&2
  exit 1
fi

docker compose config >/dev/null
docker compose --profile https config >/dev/null
docker compose build rag
docker compose --profile https run --rm --no-deps caddy validate --config /etc/caddy/Caddyfile
echo "Deployment checks passed. The services were not started."
