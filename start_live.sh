#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADB_BIN="$(cd "$ROOT/.." && pwd)/.tools/platform-tools/adb"
if [[ -z "${STRONGHOLD_ADB_PATH:-}" && -x "$ADB_BIN" ]]; then
  export STRONGHOLD_ADB_PATH="$ADB_BIN"
fi
exec "$ROOT/.venv/bin/python" -X utf8 "$ROOT/stronghold_maa/run_live.py" "$@"
