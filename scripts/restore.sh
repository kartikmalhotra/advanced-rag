#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "Usage: bash scripts/restore.sh path/to/rag-backup.sqlite3" >&2
  exit 2
fi

rag_project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$rag_project_dir"
rag_restore_source="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$1")"

echo "This replaces the current RAG database with: ${rag_restore_source}"
read -r -p 'Type RESTORE to continue: ' rag_restore_confirmation
if [[ "$rag_restore_confirmation" != "RESTORE" ]]; then
  echo "Restore cancelled."
  exit 1
fi

bash scripts/backup.sh
docker compose stop rag
trap 'docker compose start rag >/dev/null 2>&1 || true' EXIT

docker compose run --rm --no-deps \
  -v "${rag_restore_source}:/tmp/rag-restore-source.sqlite3:ro" \
  rag python -c "import os, sqlite3; source=sqlite3.connect('file:/tmp/rag-restore-source.sqlite3?mode=ro', uri=True); check=source.execute('PRAGMA integrity_check').fetchone()[0]; tables={r[0] for r in source.execute(\"SELECT name FROM sqlite_master WHERE type='table'\")}; required={'documents','chunks','chunks_fts','conversations','messages','feedback'}; assert check == 'ok', check; assert required <= tables, 'backup is missing required tables'; destination=sqlite3.connect('/app/data/rag-restore.sqlite3'); source.backup(destination); destination.close(); source.close(); [os.unlink('/app/data/rag.sqlite3' + suffix) for suffix in ('-wal', '-shm') if os.path.exists('/app/data/rag.sqlite3' + suffix)]; os.replace('/app/data/rag-restore.sqlite3', '/app/data/rag.sqlite3')"

docker compose start rag
trap - EXIT
echo "Database restored. Check the RAG service health before resuming use."
