"""Unit tests for the Linux Laptop Hardware Q&A Assistant POC."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import HardwareAssistantAgent
from parser import (
    build_tool_response,
    normalize_output,
    parse_structured_output,
    strip_noise,
    truncate_output,
)
from system_tools import (
    ALLOWED_COMMANDS,
    MOCK_DMIDECODE_MEMORY,
    SecurityViolationError,
    execute_system_command,
    validate_command,
)

# ---------------------------------------------------------------------------
# Step 1: Security & Tool Execution Engine tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dangerous_cmd",
    [
        "rm -rf",
        "rm -rf /",
        "cat /etc/passwd",
        "lscpu; reboot",
        "lscpu && whoami",
        "lscpu || id",
        "free -h | grep Mem",
        "lscpu > /tmp/out.txt",
        "cat < /etc/shadow",
        "lscpu $(whoami)",
        "lscpu `id`",
        "lscpu --extra-flag",
        "dmidecode -t bios",
        "",
        "   ",
    ],
)
def test_dangerous_commands_blocked(dangerous_cmd: str) -> None:
    """Dangerous, non-allow-listed, or shell-injected commands must be rejected."""
    with patch("system_tools.subprocess.run") as mock_run:
        with pytest.raises(SecurityViolationError):
            execute_system_command(dangerous_cmd)
        mock_run.assert_not_called()


def test_all_allowlisted_commands_validate() -> None:
    """Every documented allow-listed command must pass validation."""
    for cmd, expected_argv in ALLOWED_COMMANDS.items():
        canonical, argv = validate_command(cmd)
        assert canonical == cmd
        assert argv == expected_argv


def test_execute_system_command_uses_shell_false() -> None:
    """Allow-listed commands execute via subprocess.run with shell=False."""
    fake_completed = SimpleNamespace(
        returncode=0,
        stdout="Architecture: x86_64\nCPU(s): 16\n",
        stderr="",
    )
    with patch("system_tools.os.name", "posix"), patch(
        "system_tools.subprocess.run", return_value=fake_completed
    ) as mock_run:
        output = execute_system_command("lscpu")

    assert "x86_64" in output
    mock_run.assert_called_once()
    args, kwargs = mock_run.call_args
    assert args[0] == ["lscpu"]
    assert kwargs["shell"] is False
    assert kwargs["timeout"] > 0


def test_dmidecode_permission_denied_graceful_handling() -> None:
    """Unprivileged dmidecode returns a clear permission error by default."""
    fake_denied = SimpleNamespace(
        returncode=1,
        stdout="",
        stderr="/dev/mem: Permission denied",
    )
    with patch("system_tools.os.name", "posix"), patch(
        "system_tools.subprocess.run", return_value=fake_denied
    ):
        output = execute_system_command("dmidecode -t memory", mock_on_unprivileged=False)

    assert "[PERMISSION_DENIED]" in output
    assert "sudo" in output.lower()


def test_dmidecode_mock_fallback_when_enabled() -> None:
    """Unprivileged dmidecode returns mock SMBIOS data when mock mode is enabled."""
    fake_denied = SimpleNamespace(
        returncode=1,
        stdout="",
        stderr="/dev/mem: Permission denied",
    )
    with patch("system_tools.os.name", "posix"), patch(
        "system_tools.subprocess.run", return_value=fake_denied
    ):
        output = execute_system_command("dmidecode -t memory", mock_on_unprivileged=True)

    assert output == MOCK_DMIDECODE_MEMORY
    assert "SODIMM" in output


def test_execute_system_command_timeout_handled() -> None:
    """Subprocess timeouts are caught and returned as readable errors."""
    with patch(
        "system_tools.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["lspci", "-nnk"], timeout=10),
    ):
        output = execute_system_command("lspci -nnk")

    assert "timed out" in output.lower()


# ---------------------------------------------------------------------------
# Step 3: Output Parser & Normalizer tests
# ---------------------------------------------------------------------------


def test_strip_noise_removes_ansi_and_excess_blank_lines() -> None:
    raw = "\x1b[32mMem:\x1b[0m   16Gi\r\n\r\n\r\n\r\nSwap:   2.0Gi   \n"
    cleaned = strip_noise(raw)
    assert "\x1b" not in cleaned
    assert cleaned == "Mem:   16Gi\n\nSwap:   2.0Gi"


def test_truncate_output_bounds_chars_and_lines() -> None:
    long_text = "\n".join(f"line {i}" for i in range(50))
    bounded = truncate_output(long_text, max_lines=10, max_chars=200)
    assert "truncated" in bounded
    assert len(bounded) <= 200


def test_normalize_output_empty_returns_marker() -> None:
    assert normalize_output("   \n\t  ") == "[EMPTY_OUTPUT]"


# ---------------------------------------------------------------------------
# Step 2 & 4: Mocked Agent Q&A Flow tests
# ---------------------------------------------------------------------------


def _make_fc_response(name: str, args: dict[str, str]) -> SimpleNamespace:
    """Build a mock Gemini response requesting a function call."""
    fc = SimpleNamespace(name=name, args=args)
    part = SimpleNamespace(function_call=fc, text=None)
    content = SimpleNamespace(role="model", parts=[part])
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content)],
        function_calls=[fc],
        text=None,
    )


def _make_text_response(text: str) -> SimpleNamespace:
    """Build a mock Gemini final text response."""
    part = SimpleNamespace(function_call=None, text=text)
    content = SimpleNamespace(role="model", parts=[part])
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content)],
        function_calls=[],
        text=text,
    )


def test_agent_ram_upgradeability_flow() -> None:
    """Agent calls dmidecode -t memory and answers RAM upgradeability."""
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fc_response("execute_hardware_command", {"command": "dmidecode -t memory"}),
        _make_text_response(
            "You have 16 GB DDR4-3200 in DIMM 0 and DIMM 1 is empty (max 64 GB), "
            "so you can upgrade your RAM."
        ),
    ]

    def fake_executor(cmd: str) -> str:
        assert cmd == "dmidecode -t memory"
        return MOCK_DMIDECODE_MEMORY

    called_tools: list[str] = []
    agent = HardwareAssistantAgent(client=mock_client, command_executor=fake_executor)
    answer = agent.ask("Can I upgrade my laptop's RAM?", on_tool_call=called_tools.append)

    assert called_tools == ["dmidecode -t memory"]
    assert "DIMM 1 is empty" in answer
    assert mock_client.models.generate_content.call_count == 2


def test_agent_ssd_nvme_and_followup_gpu_flow() -> None:
    """Agent inspects NVMe storage and preserves context for a GPU follow-up."""
    lsblk_sample = (
        "NAME        SIZE TYPE FSTYPE MOUNTPOINT\n"
        "nvme0n1   953.9G disk\n"
        "├─nvme0n1p1 512M part vfat   /boot/efi\n"
        "└─nvme0n1p2 953G part ext4   /\n"
    )
    lspci_sample = (
        "01:00.0 VGA compatible controller [0300]: NVIDIA Corporation GA107M [10de:25a0]\n"
        "\tKernel driver in use: nvidia\n"
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fc_response(
            "execute_hardware_command",
            {"command": "lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT"},
        ),
        _make_text_response("Your laptop has a 953.9 GB NVMe SSD (nvme0n1)."),
        _make_fc_response("execute_hardware_command", {"command": "lspci -nnk"}),
        _make_text_response("Your GPU is an NVIDIA GA107M using the nvidia driver."),
    ]

    def fake_executor(cmd: str) -> str:
        if cmd == "lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT":
            return lsblk_sample
        if cmd == "lspci -nnk":
            return lspci_sample
        raise AssertionError(f"Unexpected command: {cmd}")

    called_tools: list[str] = []
    agent = HardwareAssistantAgent(client=mock_client, command_executor=fake_executor)

    ssd_answer = agent.ask("Do I have an NVMe SSD?", on_tool_call=called_tools.append)
    gpu_answer = agent.ask("What about the GPU?", on_tool_call=called_tools.append)

    assert "NVMe" in ssd_answer
    assert "NVIDIA" in gpu_answer
    assert called_tools == [
        "lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT",
        "lspci -nnk",
    ]
    # History should retain both turns + tool calls/responses
    assert len(agent.history) >= 6


def test_parse_structured_output_dmidecode_and_lsblk() -> None:
    """Structured parser extracts RAM slots/max capacity and NVMe detection."""
    dmi_parsed = parse_structured_output("dmidecode -t memory", MOCK_DMIDECODE_MEMORY)
    assert dmi_parsed["max_capacity"] == "64 GB"
    assert dmi_parsed["total_slots"] == 2
    assert dmi_parsed["populated_slots"] == 1
    assert dmi_parsed["slots"][0]["manufacturer"] == "Samsung"

    lsblk_sample = (
        "NAME        SIZE TYPE FSTYPE MOUNTPOINT\n"
        "nvme0n1   953.9G disk\n"
        "├─nvme0n1p1 512M part vfat   /boot/efi\n"
    )
    lsblk_parsed = parse_structured_output(
        "lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT", lsblk_sample
    )
    assert lsblk_parsed["nvme_detected"] is True
    assert lsblk_parsed["devices"][0]["name"] == "nvme0n1"

    payload = build_tool_response("dmidecode -t memory", MOCK_DMIDECODE_MEMORY)
    assert "output" in payload and "structured" in payload


def test_agent_ollama_provider_tool_calling_flow() -> None:
    """Optional local Ollama provider executes tools and returns grounded answer."""
    agent = HardwareAssistantAgent(
        provider="ollama",
        model="llama3.1",
        command_executor=lambda cmd: "Architecture: x86_64\nCPU(s): 8\n",
    )

    responses = [
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "execute_hardware_command",
                            "arguments": {"command": "lscpu"},
                        }
                    }
                ],
            }
        },
        {
            "message": {
                "role": "assistant",
                "content": "Your CPU is x86_64 with 8 logical CPUs.",
            }
        },
    ]

    called: list[str] = []
    with patch.object(agent, "_post_ollama_chat", side_effect=responses):
        answer = agent.ask("How many CPUs do I have?", on_tool_call=called.append)

    assert called == ["lscpu"]
    assert "8 logical CPUs" in answer
