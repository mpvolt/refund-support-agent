from __future__ import annotations

import json
import mimetypes
import os
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from support_agent.agent import RefundAgent
from support_agent.store import CRMStore, TraceStore


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
crm = CRMStore(BASE_DIR / "data" / "customers.json")
trace_store = TraceStore(Path(os.getenv("TRACE_DB_PATH", BASE_DIR / "refund_traces.db")))
agent = RefundAgent(crm, trace_store, BASE_DIR / "data" / "refund_policy.md")


class SupportHandler(BaseHTTPRequestHandler):
    server_version = "NorthstarSupport/1.0"

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            self._json({"status": "ok", "customers": len(crm.customers)})
        elif path == "/api/customers":
            self._json(crm.list_customers())
        elif path == "/api/policy":
            self._json({"version": "2026-06-01", "text": agent.policy_text})
        elif path == "/api/traces":
            self._json(trace_store.list())
        elif path == "/":
            self._file(STATIC_DIR / "index.html")
        else:
            requested = (STATIC_DIR / path.lstrip("/")).resolve()
            if STATIC_DIR.resolve() not in requested.parents or not requested.is_file():
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            else:
                self._file(requested)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/demo/reset":
            crm.reset_demo_failures()
            self._json({"status": "reset"})
            return
        if path != "/api/chat":
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return

        body = self._read_json()
        if body is None:
            return
        message = str(body.get("message", "")).strip()
        if not message:
            self._json({"error": "message is required"}, HTTPStatus.BAD_REQUEST)
            return
        result = agent.run(message, body.get("customer_id"), body.get("order_id"))
        self._json(result)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors_headers()
        self.end_headers()

    def _read_json(self) -> dict | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 64 * 1024:
                self._json({"error": "request body too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return None
            return json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._json({"error": "invalid JSON"}, HTTPStatus.BAD_REQUEST)
            return None

    def _json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path) -> None:
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def log_message(self, format: str, *args: object) -> None:
        print(f"[support-api] {self.address_string()} {format % args}")


class DualStackServer(ThreadingHTTPServer):
    """Accept both IPv4 and IPv6 so `http://localhost` works whether the host
    resolves it to 127.0.0.1 or ::1 (macOS resolves both and browsers often
    prefer ::1)."""

    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except (AttributeError, OSError):
            pass
        super().server_bind()


def main() -> None:
    port = int(os.getenv("PORT", "8080"))
    try:
        server: ThreadingHTTPServer = DualStackServer(("::", port), SupportHandler)
    except OSError:
        # Fall back to IPv4-only if the platform has no usable IPv6 stack.
        server = ThreadingHTTPServer(("0.0.0.0", port), SupportHandler)
    print(f"Northstar support agent running at http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
