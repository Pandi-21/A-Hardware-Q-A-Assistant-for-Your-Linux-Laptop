"""Vercel Serverless Function entrypoint wrapping HardwareChatHandler."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# Ensure project root is importable when running from api/
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

from agent import HardwareAssistantAgent
from server import HardwareChatHandler

load_dotenv()


def _ensure_agent() -> None:
    if getattr(HardwareChatHandler, "agent", None) is None:
        model = os.getenv("GEMINI_MODEL") or None
        HardwareChatHandler.agent = HardwareAssistantAgent(model=model)


class handler(HardwareChatHandler):  # noqa: N801 - Vercel requires lowercase `handler`
    """Vercel Python runtime handler."""

    def _restore_path(self) -> None:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        if "__path" in params and params["__path"]:
            self.path = params["__path"][0]

    def do_GET(self) -> None:  # noqa: N802
        self._restore_path()
        _ensure_agent()
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        self._restore_path()
        _ensure_agent()
        super().do_POST()
