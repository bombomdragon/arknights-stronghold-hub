"""等待实机进入 `waiting_plan` 状态并打印结构化态势（供 Antigravity 反应式唤醒使用）。

用法：
  python wait_relay.py [--after <prev_request_id>] [--timeout 180] [--url http://127.0.0.1:8765]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from urllib import request


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", default="", help="跳过已处理过的 request_id")
    ap.add_argument("--timeout", type=float, default=180.0, help="最长等待秒数")
    ap.add_argument("--url", default="http://127.0.0.1:8765", help="Web UI 地址")
    args = ap.parse_args()

    deadline = time.monotonic() + args.timeout
    base = args.url.rstrip("/")
    while time.monotonic() < deadline:
        try:
            with request.urlopen(f"{base}/api/relay/state", timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("status") == "waiting_plan":
                rid = str(data.get("request_id") or "")
                if rid and rid != args.after:
                    print(json.dumps(data, ensure_ascii=False, indent=2), flush=True)
                    return 0
        except Exception:
            pass
        time.sleep(0.25)
    print(json.dumps({"ok": False, "status": "timeout"}, ensure_ascii=False), flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
