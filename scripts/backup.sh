#!/usr/bin/env bash
set -euo pipefail

rag_project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$rag_project_dir"

rag_backup_dir="${RAG_BACKUP_DIR:-backups}"
rag_backup_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
rag_backup_name="rag-${rag_backup_stamp}.sqlite3"
rag_container_backup="/tmp/${rag_backup_name}"

mkdir -p "$rag_backup_dir"
chmod 700 "$rag_backup_dir"
trap 'docker compose exec -T rag rm -f "$rag_container_backup" >/dev/null 2>&1 || true' EXIT

docker compose exec -T rag python -c "import sqlite3; source=sqlite3.connect('/app/data/rag.sqlite3'); destination=sqlite3.connect('${rag_container_backup}'); source.backup(destination); check=destination.execute('PRAGMA integrity_check').fetchone()[0]; destination.close(); source.close(); assert check == 'ok', check"
docker compose cp "rag:${rag_container_backup}" "${rag_backup_dir}/${rag_backup_name}"
chmod 600 "${rag_backup_dir}/${rag_backup_name}"
echo "Verified SQLite backup: ${rag_backup_dir}/${rag_backup_name}"
