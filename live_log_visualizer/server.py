"""纯 Python 标准库本地 HTTP/JSON 演示台服务端（仅监听 127.0.0.1，全链路内存白名单防护）。"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import urllib.parse
import webbrowser
from typing import Any

from . import __version__
from .catalog import LiveCatalog
from .source_manager import MAX_UPLOAD_BYTES, SourceManager


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _build_handler(ui_dir: Path, catalog: LiveCatalog, manager: SourceManager):
    ui_root = ui_dir.resolve()
    cached_meta_bytes = json.dumps(catalog.export_client_meta(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    class LiveLogHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # 保持终端清爽，仅保留启动提示
            return

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK, cache_control: str = "no-store") -> None:
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status, cache_control=cache_control)

        def _serve_ui_file(self, rel_path: str) -> None:
            if not rel_path or "\x00" in rel_path or "\\" in rel_path or ".." in rel_path.split("/"):
                self._send_json({"error": "非法静态资源路径"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                target = (ui_root / rel_path).resolve()
                target.relative_to(ui_root)
            except (OSError, ValueError):
                self._send_json({"error": "禁止越界访问静态资源"}, status=HTTPStatus.FORBIDDEN)
                return
            if not target.is_file():
                self._send_json({"error": f"资源不存在：{rel_path}"}, status=HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(target.name)
            if target.suffix == ".js" or target.suffix == ".mjs":
                mime = "application/javascript; charset=utf-8"
            elif target.suffix == ".css":
                mime = "text/css; charset=utf-8"
            elif target.suffix == ".html":
                mime = "text/html; charset=utf-8"
            elif target.suffix == ".svg":
                mime = "image/svg+xml"
            else:
                mime = mime or "application/octet-stream"
            self._send_bytes(target.read_bytes(), mime, cache_control="no-cache")

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._serve_ui_file("index.html")
                return

            if path.startswith("/ui/"):
                self._serve_ui_file(path[4:])
                return

            if path == "/api/health":
                self._send_json({"ok": True, "version": __version__})
                return

            if path == "/api/meta":
                self._send_bytes(cached_meta_bytes, "application/json; charset=utf-8", cache_control="public, max-age=300")
                return

            if path == "/api/sessions":
                self._send_json(manager.list_sessions())
                return

            if path == "/api/session":
                sid = (qs.get("id") or [""])[0]
                sess = manager.get_session(sid)
                if sess is None:
                    self._send_json({"error": f"未找到指定会话：{sid}"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(sess)
                return

            if path == "/api/live":
                self._send_json(manager.get_live_status())
                return

            if path == "/api/avatar":
                nm = (qs.get("name") or [""])[0]
                elite_flag = (qs.get("elite") or ["0"])[0] in ("1", "true", "True")
                got = catalog.read_avatar(nm, elite=elite_flag)
                if got is None:
                    self._send_json({"error": "未找到干员头像"}, status=HTTPStatus.NOT_FOUND)
                    return
                raw, mime = got
                self._send_bytes(raw, mime, cache_control="public, max-age=86400")
                return

            if path == "/api/frame":
                key = (qs.get("key") or [""])[0]
                got = manager.read_frame(key)
                if got is None:
                    self._send_json({"error": "未找到实机截图帧"}, status=HTTPStatus.NOT_FOUND)
                    return
                raw, mime = got
                self._send_bytes(raw, mime, cache_control="no-cache")
                return

            self._send_json({"error": f"未知接口：{path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/api/upload":
                self._send_json({"error": f"不支持的写入接口：{parsed.path}"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json({"error": "无效的请求长度头"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length <= 0 or length > MAX_UPLOAD_BYTES + 4096:
                self._send_json({"error": "上传内容为空或超出 16 MB 上限"}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            body = self.rfile.read(length)
            try:
                payload = json.loads(body.decode("utf-8"))
            except ValueError:
                self._send_json({"error": "请求体必须为合法 JSON"}, status=HTTPStatus.BAD_REQUEST)
                return
            if not isinstance(payload, dict) or not isinstance(payload.get("content"), str):
                self._send_json({"error": "缺少 content 文本字段"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                res = manager.ingest_upload(str(payload.get("filename") or "pasted.log"), payload["content"])
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(res)

    return LiveLogHandler


def create_server(repo_root: Path, host: str = "127.0.0.1", port: int = 8785) -> ThreadingHTTPServer:
    """构建并返回就绪的本地 HTTP 演示台服务实例。"""
    root = repo_root.resolve()
    ui_dir = Path(__file__).resolve().parent / "ui"
    catalog = LiveCatalog.load(root)
    manager = SourceManager(root, catalog)
    handler_cls = _build_handler(ui_dir, catalog, manager)
    return _ReusableThreadingHTTPServer((host, port), handler_cls)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="《卫戍协议》实机日志可视化演示台本地服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（固定本机回环 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8785, help="监听端口（默认 8785）")
    parser.add_argument("--no-browser", action="store_true", help="仅启动服务，不自动打开浏览器")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    srv = create_server(repo_root, host=args.host, port=args.port)
    actual_port = srv.server_address[1]
    url = f"http://{args.host}:{actual_port}/"
    print(f"[PRTS 实机日志演示台] 已启动：{url}", flush=True)
    print("[PRTS 实机日志演示台] 按 Ctrl+C 安全退出。演播纯净模式快捷键：H | 播放/暂停：Space", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[PRTS 实机日志演示台] 已安全关闭。", flush=True)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
