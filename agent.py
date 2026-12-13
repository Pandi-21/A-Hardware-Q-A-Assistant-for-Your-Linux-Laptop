"""LLM tool-calling agent for Linux hardware Q&A (Gemini default, optional Ollama)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from google import genai
from google.genai import types

from parser import build_tool_response, normalize_output
from system_tools import (
    ALLOWED_COMMANDS,
    SecurityViolationError,
    execute_system_command,
)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OLLAMA_MODEL = "llama3.1"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
MAX_TOOL_ITERATIONS = 8

SYSTEM_PROMPT = """You are a Linux Hardware Assistant. Never guess hardware specs. Always call system inspection tools to fetch ground-truth data.

Guidelines:
1. Always inspect the machine using `execute_hardware_command` before answering questions about CPU, RAM, storage/SSD, GPU/PCI devices, or battery.
2. You may call multiple tools if needed (for example, `dmidecode -t memory` and `free -h` to answer RAM upgradeability questions).
3. If data is insufficient, a tool is unavailable, or command output is empty or blocked by permissions, state clearly that you don't know or lack root permissions.
4. Be concise, accurate, and cite the observed hardware values directly from the tool output."""

_HARDWARE_TOOL_DECLARATION = types.FunctionDeclaration(
    name="execute_hardware_command",
    description=(
        "Execute a read-only Linux hardware inspection command from the strict "
        "allow-list and return its normalized output."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "command": types.Schema(
                type=types.Type.STRING,
                description="Exact allow-listed Linux hardware inspection command to run.",
                enum=list(ALLOWED_COMMANDS.keys()),
            ),
        },
        required=["command"],
    ),
)

HARDWARE_TOOL = types.Tool(function_declarations=[_HARDWARE_TOOL_DECLARATION])

OLLAMA_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "execute_hardware_command",
            "description": (
                "Execute a read-only Linux hardware inspection command from the strict "
                "allow-list and return its normalized output."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Exact allow-listed Linux hardware inspection command to run.",
                        "enum": list(ALLOWED_COMMANDS.keys()),
                    }
                },
                "required": ["command"],
            },
        },
    }
]


class HardwareAssistantAgent:
    """Conversational hardware agent with strict read-only tools (Gemini or Ollama)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        ollama_base_url: str | None = None,
        client: Any | None = None,
        command_executor: Callable[[str], str] = execute_system_command,
    ) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
        if self.provider not in {"gemini", "ollama"}:
            raise ValueError(
                f"Unsupported LLM_PROVIDER {self.provider!r}. Use 'gemini' or 'ollama'."
            )

        self._command_executor = command_executor
        self.history: list[types.Content] = []
        self.ollama_history: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        if self.provider == "ollama":
            self.model = model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
            self.ollama_base_url = (
                ollama_base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
            ).rstrip("/")
            self.client = client
        else:
            self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
            self.ollama_base_url = ""
            if client is not None:
                self.client = client
            else:
                resolved_key = api_key or os.getenv("GEMINI_API_KEY")
                if not resolved_key:
                    raise ValueError(
                        "GEMINI_API_KEY is not set. Export GEMINI_API_KEY, set it in .env, "
                        "or set LLM_PROVIDER=ollama for local inference."
                    )
                self.client = genai.Client(api_key=resolved_key)

    def reset_history(self) -> None:
        """Clear conversational memory."""
        self.history.clear()
        self.ollama_history = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _run_tool(
        self,
        tool_name: str,
        command: str,
        *,
        on_tool_call: Callable[[str], None] | None,
        on_tool_result: Callable[[str, str], None] | None,
    ) -> dict[str, Any]:
        """Validate, execute, normalize, and structure a single tool invocation."""
        if on_tool_call is not None:
            on_tool_call(command)

        if tool_name != "execute_hardware_command":
            msg = f"[ERROR] Unknown tool `{tool_name}`."
            if on_tool_result is not None:
                on_tool_result(command, msg)
            return {"output": msg}

        try:
            raw_output = self._command_executor(command)
            payload = build_tool_response(command, raw_output)
        except SecurityViolationError as exc:
            blocked = f"[SECURITY_BLOCKED] {exc}"
            payload = {"output": blocked}

        if on_tool_result is not None:
            on_tool_result(command, str(payload["output"]))
        return payload

    def ask(
        self,
        user_message: str,
        *,
        on_tool_call: Callable[[str], None] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
    ) -> str:
        """Send a user question, execute any requested tools, and return the final answer."""
        if not user_message.strip():
            return "Please enter a hardware question."

        if self.provider == "ollama":
            return self._ask_ollama(
                user_message,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
            )

        return self._ask_gemini(
            user_message,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
        )

    def _ask_gemini(
        self,
        user_message: str,
        *,
        on_tool_call: Callable[[str], None] | None,
        on_tool_result: Callable[[str, str], None] | None,
    ) -> str:
        self.history.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_message)],
            )
        )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[HARDWARE_TOOL],
            temperature=0.1,
        )

        for _ in range(MAX_TOOL_ITERATIONS):
            response = self.client.models.generate_content(
                model=self.model,
                contents=self.history,
                config=config,
            )

            candidates = getattr(response, "candidates", None) or []
            if candidates and getattr(candidates[0], "content", None) is not None:
                self.history.append(candidates[0].content)

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                text = getattr(response, "text", None)
                return (
                    text.strip()
                    if isinstance(text, str) and text.strip()
                    else "I could not generate a response from the available tool output."
                )

            response_parts: list[types.Part] = []
            for fc in function_calls:
                args = getattr(fc, "args", None) or {}
                command = str(args.get("command", ""))
                payload = self._run_tool(
                    fc.name,
                    command,
                    on_tool_call=on_tool_call,
                    on_tool_result=on_tool_result,
                )
                response_parts.append(
                    types.Part.from_function_response(
                        name=fc.name,
                        response=payload,
                    )
                )

            self.history.append(types.Content(role="user", parts=response_parts))

        return (
            "I reached the maximum number of tool inspection steps without completing "
            "the answer. Please try rephrasing your question."
        )

    def _post_ollama_chat(self) -> dict[str, Any]:
        """Call the local Ollama /api/chat endpoint with tool definitions."""
        body = json.dumps(
            {
                "model": self.model,
                "messages": self.ollama_history,
                "tools": OLLAMA_TOOLS,
                "stream": False,
                "options": {"temperature": 0.1},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach local Ollama at {self.ollama_base_url}: {exc}"
            ) from exc

    def _ask_ollama(
        self,
        user_message: str,
        *,
        on_tool_call: Callable[[str], None] | None,
        on_tool_result: Callable[[str, str], None] | None,
    ) -> str:
        self.ollama_history.append({"role": "user", "content": user_message})

        for _ in range(MAX_TOOL_ITERATIONS):
            data = self._post_ollama_chat()
            message = data.get("message") or {}
            self.ollama_history.append(message)

            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                content = str(message.get("content", "")).strip()
                return (
                    content
                    if content
                    else "I could not generate a response from the available tool output."
                )

            for tc in tool_calls:
                fn = tc.get("function") or {}
                name = str(fn.get("name", ""))
                raw_args = fn.get("arguments") or {}
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except ValueError:
                        raw_args = {}
                command = str(raw_args.get("command", ""))
                payload = self._run_tool(
                    name,
                    command,
                    on_tool_call=on_tool_call,
                    on_tool_result=on_tool_result,
                )
                self.ollama_history.append(
                    {
                        "role": "tool",
                        "content": normalize_output(json.dumps(payload)),
                    }
                )

        return (
            "I reached the maximum number of tool inspection steps without completing "
            "the answer. Please try rephrasing your question."
        )
