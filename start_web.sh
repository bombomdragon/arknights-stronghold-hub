#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADB_BIN="$(cd "$ROOT/.." && pwd)/.tools/platform-tools/adb"
if [[ -z "${STRONGHOLD_ADB_PATH:-}" && -x "$ADB_BIN" ]]; then
  export STRONGHOLD_ADB_PATH="$ADB_BIN"
fi
PORT="${1:-8765}"
echo "🚀 启动卫戍协议 AI 作战台: http://127.0.0.1:${PORT}"
echo "   ADB: ${STRONGHOLD_ADB_PATH:-自动探测}"
exec "$ROOT/.venv/bin/python" -X utf8 "$ROOT/stronghold_maa/web_ui.py" --port "$PORT"
