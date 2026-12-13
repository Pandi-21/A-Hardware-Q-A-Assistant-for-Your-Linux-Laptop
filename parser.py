"""Output parser and normalizer for Linux hardware CLI tool outputs."""

from __future__ import annotations

import re
from typing import Any, Final

# Matches ANSI/VT100 escape sequences.
_ANSI_ESCAPE_RE: Final[re.Pattern[str]] = re.compile(
    r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])"
)

# Matches control characters except newline (\n) and tab (\t).
_CONTROL_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Collapses 3 or more consecutive blank lines into 2 newlines.
_EXCESS_NEWLINES_RE: Final[re.Pattern[str]] = re.compile(r"\n{3,}")

DEFAULT_MAX_CHARS: Final[int] = 6000
DEFAULT_MAX_LINES: Final[int] = 150


def strip_noise(raw_output: str, command: str | None = None) -> str:
    """Remove ANSI codes, control characters, and redundant whitespace from raw output."""
    if not raw_output:
        return ""

    cleaned = raw_output.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _ANSI_ESCAPE_RE.sub("", cleaned)
    cleaned = _CONTROL_CHAR_RE.sub("", cleaned)

    lines = [line.rstrip() for line in cleaned.split("\n")]

    # Command-specific boilerplate trimming
    if command == "dmidecode -t memory":
        boilerplate_prefixes = (
            "# dmidecode",
            "Getting SMBIOS data from sysfs.",
            "SMBIOS ",
        )
        lines = [
            line
            for line in lines
            if not any(line.startswith(prefix) for prefix in boilerplate_prefixes)
        ]

    cleaned = "\n".join(lines)
    cleaned = _EXCESS_NEWLINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def truncate_output(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_lines: int = DEFAULT_MAX_LINES,
) -> str:
    """Truncate output to bounded lines and characters to protect LLM context limits."""
    if not text:
        return ""

    lines = text.split("\n")
    if len(lines) > max_lines:
        omitted_lines = len(lines) - max_lines
        lines = lines[:max_lines]
        text = "\n".join(lines) + f"\n... [truncated {omitted_lines} additional lines]"

    if len(text) > max_chars:
        omitted_chars = len(text) - max_chars
        suffix = f"\n... [truncated {omitted_chars} additional chars]"
        keep = max(0, max_chars - len(suffix))
        text = text[:keep].rstrip() + suffix

    return text


def normalize_output(
    raw_output: str,
    *,
    command: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_lines: int = DEFAULT_MAX_LINES,
) -> str:
    """Clean and bound raw command output before returning it to the LLM."""
    cleaned = strip_noise(raw_output, command=command)
    if not cleaned:
        return "[EMPTY_OUTPUT]"
    return truncate_output(cleaned, max_chars=max_chars, max_lines=max_lines)


def _extract_kv_pairs(text: str) -> dict[str, str]:
    """Extract `Key: Value` pairs from key-value style CLI output."""
    pairs: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        k = key.strip()
        v = value.strip()
        if k and v and k not in pairs:
            pairs[k] = v
    return pairs


def _parse_dmidecode_memory(text: str) -> dict[str, Any]:
    """Parse SMBIOS memory array and DIMM slots from `dmidecode -t memory`."""
    data: dict[str, Any] = {}
    max_cap = re.search(r"Maximum Capacity:\s*(.+)", text)
    num_dev = re.search(r"Number Of Devices:\s*(\d+)", text)
    if max_cap:
        data["max_capacity"] = max_cap.group(1).strip()
    if num_dev:
        data["total_slots"] = int(num_dev.group(1))

    slots: list[dict[str, str]] = []
    blocks = re.split(r"(?=Memory Device\b)", text)
    for block in blocks:
        if not block.startswith("Memory Device"):
            continue
        kv = _extract_kv_pairs(block)
        slot_info = {
            k: kv[src]
            for src, k in (
                ("Locator", "locator"),
                ("Size", "size"),
                ("Type", "type"),
                ("Speed", "speed"),
                ("Form Factor", "form_factor"),
                ("Manufacturer", "manufacturer"),
                ("Part Number", "part_number"),
            )
            if src in kv
        }
        if slot_info:
            slots.append(slot_info)

    if slots:
        data["slots"] = slots
        data["populated_slots"] = sum(
            1
            for s in slots
            if s.get("size", "").lower() not in {"", "no module installed", "unknown"}
        )
    return data


def _parse_lsblk(text: str) -> dict[str, Any]:
    """Parse block devices and detect NVMe drives from `lsblk` output."""
    devices: list[dict[str, str]] = []
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2 or not lines[0].lstrip().startswith("NAME"):
        return {}

    for line in lines[1:]:
        cleaned_line = re.sub(r"^[├└│─\s]+", "", line).strip()
        parts = cleaned_line.split()
        if len(parts) >= 3:
            devices.append(
                {
                    "name": parts[0],
                    "size": parts[1],
                    "type": parts[2],
                    "fstype": parts[3] if len(parts) > 3 else "",
                    "mountpoint": parts[4] if len(parts) > 4 else "",
                }
            )
    if not devices:
        return {}
    return {
        "devices": devices,
        "nvme_detected": any("nvme" in d["name"].lower() for d in devices),
    }


def _parse_free(text: str) -> dict[str, Any]:
    """Parse `free -h` memory summary."""
    for line in text.splitlines():
        if line.startswith("Mem:"):
            parts = line.split()
            if len(parts) >= 4:
                return {
                    "total": parts[1],
                    "used": parts[2],
                    "free": parts[3],
                    "available": parts[6] if len(parts) > 6 else "",
                }
    return {}


_ERROR_PREFIXES: Final[tuple[str, ...]] = (
    "[ERROR]",
    "[PERMISSION_DENIED]",
    "[EMPTY_OUTPUT]",
    "[EXIT_CODE",
    "[SECURITY_BLOCKED]",
)


def parse_structured_output(command: str, raw_output: str) -> dict[str, Any]:
    """Extract structured JSON-friendly fields from known hardware tool outputs."""
    cleaned = strip_noise(raw_output, command=command)
    if not cleaned or cleaned.startswith(_ERROR_PREFIXES):
        return {}

    if command == "dmidecode -t memory":
        parsed = _parse_dmidecode_memory(cleaned)
        if parsed:
            return parsed
        # Fallback for key-value style output (e.g. Windows CIM)
        kv = _extract_kv_pairs(cleaned)
        return kv if kv else {}

    if command == "lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT":
        parsed = _parse_lsblk(cleaned)
        return parsed if parsed else _extract_kv_pairs(cleaned)

    if command == "free -h":
        parsed = _parse_free(cleaned)
        return parsed if parsed else _extract_kv_pairs(cleaned)

    if command in (
        "lscpu",
        "cat /proc/meminfo",
        "upower -i /org/freedesktop/UPower/devices/battery_BAT0",
    ):
        return _extract_kv_pairs(cleaned)

    return {}


def build_tool_response(command: str, raw_output: str) -> dict[str, Any]:
    """Return both normalized text and structured fields for LLM tool responses."""
    normalized = normalize_output(raw_output, command=command)
    structured = parse_structured_output(command, raw_output)
    payload: dict[str, Any] = {"output": normalized}
    if structured:
        payload["structured"] = structured
    return payload
