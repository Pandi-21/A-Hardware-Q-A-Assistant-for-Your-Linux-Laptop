"""Security and read-only system tool execution engine for Linux hardware inspection."""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from typing import Final

# Explicit allow-list mapping canonical command strings to exact argv tuples.
# Using exact command strings and pre-tokenized argv prevents argument injection.
ALLOWED_COMMANDS: Final[dict[str, tuple[str, ...]]] = {
    "lscpu": ("lscpu",),
    "free -h": ("free", "-h"),
    "lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT": (
        "lsblk",
        "-o",
        "NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT",
    ),
    "lspci -nnk": ("lspci", "-nnk"),
    "dmidecode -t memory": ("dmidecode", "-t", "memory"),
    "cat /proc/meminfo": ("cat", "/proc/meminfo"),
    "upower -i /org/freedesktop/UPower/devices/battery_BAT0": (
        "upower",
        "-i",
        "/org/freedesktop/UPower/devices/battery_BAT0",
    ),
}

# Read-only native Windows CIM/PowerShell equivalents used ONLY when running on Windows,
# so local testing on Windows returns real host hardware instead of mock data.
WINDOWS_NATIVE_COMMANDS: Final[dict[str, tuple[str, ...]]] = {
    "lscpu": (
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_Processor | Select-Object Name, Manufacturer, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed | Format-List",
    ),
    "free -h": (
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_OperatingSystem | Select-Object @{N='TotalRAM_GB';E={[math]::Round($_.TotalVisibleMemorySize/1MB,2)}}, @{N='FreeRAM_GB';E={[math]::Round($_.FreePhysicalMemory/1MB,2)}} | Format-List",
    ),
    "cat /proc/meminfo": (
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_OperatingSystem | Select-Object @{N='MemTotal_kB';E={$_.TotalVisibleMemorySize}}, @{N='MemFree_kB';E={$_.FreePhysicalMemory}} | Format-List",
    ),
    "dmidecode -t memory": (
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_PhysicalMemory | Select-Object BankLabel, DeviceLocator, @{N='Capacity_GB';E={[math]::Round($_.Capacity/1GB,2)}}, Speed, Manufacturer, PartNumber | Format-List; Get-CimInstance Win32_PhysicalMemoryArray | Select-Object MemoryDevices, @{N='MaxCapacity_GB';E={[math]::Round($_.MaxCapacity/1MB,2)}} | Format-List",
    ),
    "lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT": (
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_DiskDrive | Select-Object Model, MediaType, InterfaceType, @{N='Size_GB';E={[math]::Round($_.Size/1GB,2)}} | Format-List; Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | Select-Object DeviceID, FileSystem, @{N='Size_GB';E={[math]::Round($_.Size/1GB,2)}}, @{N='Free_GB';E={[math]::Round($_.FreeSpace/1GB,2)}} | Format-Table -AutoSize",
    ),
    "lspci -nnk": (
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_VideoController | Select-Object Name, AdapterCompatibility, DriverVersion, @{N='VRAM_GB';E={[math]::Round($_.AdapterRAM/1GB,2)}} | Format-List",
    ),
    "upower -i /org/freedesktop/UPower/devices/battery_BAT0": (
        "powershell",
        "-NoProfile",
        "-Command",
        "Get-CimInstance Win32_Battery | Select-Object Name, Status, EstimatedChargeRemaining, EstimatedRunTime | Format-List",
    ),
}

# Shell metacharacters and operators strictly forbidden in any input.
FORBIDDEN_SHELL_TOKENS: Final[tuple[str, ...]] = (
    ";",
    "&&",
    "||",
    "|",
    ">",
    "<",
    "`",
    "$(",
    "${",
    "\n",
    "\r",
)

DEFAULT_TIMEOUT_SECONDS: Final[int] = 10

# Realistic mock output for dmidecode when running unprivileged in POC/demo mode.
MOCK_DMIDECODE_MEMORY: Final[str] = """[MOCK DATA - unprivileged fallback]
# dmidecode 3.5
Getting SMBIOS data from sysfs.
SMBIOS 3.3.0 present.

Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tError Correction Type: None
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 2

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0010
\tTotal Width: 64 bits
\tData Width: 64 bits
\tSize: 16 GB
\tForm Factor: SODIMM
\tLocator: DIMM 0
\tBank Locator: P0 CHANNEL A
\tType: DDR4
\tType Detail: Synchronous Unbuffered (Unregistered)
\tSpeed: 3200 MT/s
\tManufacturer: Samsung
\tPart Number: M471A2K43EB1-CWE

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0010
\tTotal Width: Unknown
\tData Width: Unknown
\tSize: No Module Installed
\tForm Factor: SODIMM
\tLocator: DIMM 1
\tBank Locator: P0 CHANNEL B
\tType: Unknown
"""


class SecurityViolationError(ValueError):
    """Raised when a command fails allow-list or shell-operator validation."""


@dataclass(frozen=True)
class CommandResult:
    """Structured result from a system command execution."""

    command: str
    returncode: int
    stdout: str
    stderr: str
    used_mock: bool = False


def validate_command(command: str) -> tuple[str, tuple[str, ...]]:
    """Validate a command string against forbidden operators and the explicit allow-list.

    Returns:
        A tuple of (canonical_command, argv_tuple).

    Raises:
        SecurityViolationError: If the command contains shell operators or is not allow-listed.
    """
    if not isinstance(command, str) or not command.strip():
        raise SecurityViolationError("Command must be a non-empty string.")

    for token in FORBIDDEN_SHELL_TOKENS:
        if token in command:
            raise SecurityViolationError(
                f"Blocked forbidden shell operator/sequence {token!r} in command: {command!r}"
            )

    try:
        parsed_tokens = tuple(shlex.split(command))
    except ValueError as exc:
        raise SecurityViolationError(f"Malformed command syntax: {exc}") from exc

    canonical = " ".join(parsed_tokens)
    if canonical not in ALLOWED_COMMANDS:
        raise SecurityViolationError(
            f"Command {canonical!r} is not in the explicit read-only allow-list."
        )

    expected_argv = ALLOWED_COMMANDS[canonical]
    if parsed_tokens != expected_argv:
        raise SecurityViolationError(
            f"Command tokens {parsed_tokens!r} do not match expected {expected_argv!r}."
        )

    return canonical, expected_argv


def _is_permission_error(returncode: int, stderr: str) -> bool:
    """Detect common Linux privilege/permission errors."""
    lowered = stderr.lower()
    return returncode != 0 and (
        "permission denied" in lowered
        or "operation not permitted" in lowered
        or "must be root" in lowered
        or "/dev/mem" in lowered
    )


def execute_system_command(
    command: str,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    mock_on_unprivileged: bool | None = None,
) -> str:
    """Validate and execute an allow-listed read-only Linux hardware command.

    Args:
        command: The exact command string to run.
        timeout: Subprocess timeout in seconds.
        mock_on_unprivileged: If True, return mock output when `dmidecode -t memory`
            fails due to missing root privileges. Defaults to env var
            `HARDWARE_QA_MOCK_SUDO` ("1"/"true").

    Returns:
        Combined stdout/stderr output string, or a clear diagnostic message.

    Raises:
        SecurityViolationError: If the command is blocked by the security layer.
    """
    canonical, argv = validate_command(command)

    if os.name == "nt" and canonical in WINDOWS_NATIVE_COMMANDS:
        argv = WINDOWS_NATIVE_COMMANDS[canonical]

    if mock_on_unprivileged is None:
        mock_on_unprivileged = os.getenv("HARDWARE_QA_MOCK_SUDO", "").lower() in (
            "1",
            "true",
            "yes",
        )

    try:
        completed = subprocess.run(
            list(argv),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        if canonical == "dmidecode -t memory" and mock_on_unprivileged:
            return MOCK_DMIDECODE_MEMORY
        return (
            f"[ERROR] Tool `{argv[0]}` is not installed or not found in PATH on this system."
        )
    except subprocess.TimeoutExpired:
        return f"[ERROR] Command `{canonical}` timed out after {timeout} seconds."
    except OSError as exc:
        return f"[ERROR] OS error executing `{canonical}`: {exc}"

    stdout = completed.stdout or ""
    stderr = completed.stderr or ""

    # Handle privileged commands (e.g., dmidecode) gracefully when unprivileged.
    if canonical == "dmidecode -t memory" and _is_permission_error(
        completed.returncode, stderr
    ):
        if mock_on_unprivileged:
            return MOCK_DMIDECODE_MEMORY
        return (
            "[PERMISSION_DENIED] `dmidecode -t memory` requires root (sudo) privileges "
            "to read SMBIOS/DMI tables. Re-run with sudo or set HARDWARE_QA_MOCK_SUDO=1 "
            "for demo data.\n"
            f"stderr: {stderr.strip()}"
        )

    if completed.returncode != 0:
        combined = "\n".join(part for part in (stdout.strip(), stderr.strip()) if part)
        return (
            f"[EXIT_CODE {completed.returncode}] Command `{canonical}` returned an error:\n"
            f"{combined or '(no output)'}"
        )

    if not stdout.strip() and stderr.strip():
        return stderr.strip()

    return stdout if stdout.strip() else f"[EMPTY_OUTPUT] `{canonical}` produced no output."
