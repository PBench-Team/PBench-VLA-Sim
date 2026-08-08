"""Read-only local server for the tic-tac-toe state browser."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from tasks.tic_tac_toe import catalog

HERE = Path(__file__).resolve().parent
WEB_DIR = HERE

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


def catalog_payload() -> dict:
    return catalog.catalog_payload()


class Handler(BaseHTTPRequestHandler):
    server_version = "tic-tac-toe-browser/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        try:
            data = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header(
            "Content-Type", CONTENT_TYPES.get(path.suffix, "application/octet-stream")
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = unquote(urlsplit(self.path).path)
        if path == "/api/catalog":
            self._send_json(200, catalog_payload())
            return
        rel = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not target.is_relative_to(WEB_DIR.resolve()):
            self.send_error(403)
            return
        self._send_file(target)

    def do_POST(self) -> None:
        self.send_error(405)

    def log_request(
        self,
        code: int | str = "-",
        size: int | str = "-",
    ) -> None:
        try:
            status_code = int(code)
        except (TypeError, ValueError):
            return
        if status_code >= 400:
            print(
                f'[server] {self.address_string()} "{self.requestline}" '
                f"{status_code} {size}",
                file=sys.stderr,
            )


def serve(*, port: int = 8000) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"井字棋唯一最优状态浏览器: http://127.0.0.1:{port}/  (Ctrl+C 退出)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["Handler", "catalog_payload", "serve"]
