"""Lightweight web server serving the HTML/CSS/JS Chatbot UI and Gemini API."""

from __future__ import annotations

import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent import HardwareAssistantAgent

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"


class HardwareChatHandler(BaseHTTPRequestHandler):
    """HTTP handler for the Hardware Q&A Chatbot UI and JSON API."""

    agent: HardwareAssistantAgent

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/api/index"):
            if not INDEX_FILE.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html not found"})
                return
            html = INDEX_FILE.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/reset":
            self.agent.reset_history()
            self._send_json(HTTPStatus.OK, {"status": "cleared"})
            return

        if path != "/api/chat":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        message = str(payload.get("message", "")).strip()
        if not message:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Message cannot be empty"})
            return

        tools_called: list[dict[str, str]] = []

        def record_tool_result(command: str, output: str) -> None:
            tools_called.append({"command": command, "output": output})

        try:
            answer = self.agent.ask(message, on_tool_result=record_tool_result)
        except Exception as exc:  # noqa: BLE001
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"Agent error: {exc}"},
            )
            return

        self._send_json(
            HTTPStatus.OK,
            {"answer": answer, "tools_called": tools_called},
        )

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console logs clean
        return


def main() -> int:
    load_dotenv()
    model = os.getenv("GEMINI_MODEL") or None
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))

    try:
        HardwareChatHandler.agent = HardwareAssistantAgent(model=model)
    except ValueError as exc:
        print(f"Configuration Error: {exc}", file=sys.stderr)
        return 1

    server = ThreadingHTTPServer((host, port), HardwareChatHandler)
    print(f"Hardware Q&A Chatbot UI running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
