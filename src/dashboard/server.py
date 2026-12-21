"""Lightweight zero-dependency HTTP server for the Magi minimalistic dark-theme 3D dashboard.

Serves static files from `src/assets/` and bridges live metrics + interactive 3D solve
requests directly to `DashboardBridge` (or a standalone trained checkpoint).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
from urllib.parse import urlparse


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def _make_handler(bridge):
    class MagiDashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Keep training console output clean
            return

        def _send_json(self, payload: dict, status: int = 200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _serve_file(self, rel_path: str):
            safe_path = (ASSETS_DIR / rel_path).resolve()
            if not str(safe_path).startswith(str(ASSETS_DIR.resolve())) or not safe_path.is_file():
                self.send_error(404, "Asset not found")
                return
            mime, _ = mimetypes.guess_type(str(safe_path))
            data = safe_path.read_bytes()
            self.send_response(200)
            ctype = mime or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/state":
                self._send_json(bridge.snapshot())
                return
            if path == "/api/health":
                self._send_json({"ok": True})
                return

            if path == "/" or path == "":
                self._serve_file("index.html")
                return
            self._serve_file(path.lstrip("/"))

        def do_POST(self):
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json({"error": "Invalid JSON body"}, status=400)
                return

            if parsed.path == "/api/control":
                action = body.get("action")
                if action == "pause":
                    bridge.paused = True
                elif action == "resume":
                    bridge.paused = False
                elif action == "save":
                    bridge.save_requested = True
                elif action == "stop":
                    bridge.stop_requested = True
                else:
                    self._send_json({"error": f"Unknown action: {action}"}, status=400)
                    return
                self._send_json({"ok": True, "action": action})
                return

            if parsed.path == "/api/solve":
                try:
                    res = bridge.solve_custom(
                        depth=int(body.get("depth", 10)),
                        mode=str(body.get("mode", "solve")),
                        num_syms=int(body.get("num_syms", 8)),
                        restarts=int(body.get("restarts", 2)),
                        custom_colors=body.get("colors"),
                        model_source=str(body.get("model_source", "live")),
                    )
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return

            self._send_json({"error": "Not found"}, status=404)

    return MagiDashboardHandler


class DashboardServer:
    """Runs the live dashboard in a background daemon thread."""

    def __init__(self, bridge, host: str = "127.0.0.1", port: int = 8080):
        self.bridge = bridge
        self.host = host
        self.port = port
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        handler = _make_handler(self.bridge)
        # Try requested port; fall back to next open port if busy
        for offset in range(10):
            try:
                self._httpd = ThreadingHTTPServer((self.host, self.port + offset), handler)
                self.port = self.port + offset
                break
            except OSError:
                continue
        if self._httpd is None:
            raise RuntimeError("Could not bind a local port for the Magi dashboard.")

        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
