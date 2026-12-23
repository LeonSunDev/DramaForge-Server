"""Detect and install FFmpeg for the explicit installation workflow."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from app.ops import OpsError
from app.ops.tela_diagnostics import tool_details as probe_tool

if TYPE_CHECKING:
    from app.config.settings import Settings

Log = Callable[[str], None]


def _linux_family(release: Mapping[str, str]) -> str | None:
    identities = {release.get("ID", "").lower(), *(release.get("ID_LIKE", "").lower().split())}
    if identities & {"debian", "ubuntu", "linuxmint", "pop", "raspbian"}:
        return "debian"
    if identities & {"fedora", "rhel", "centos", "rocky", "almalinux", "amzn", "ol", "oracle"}:
        return "redhat"
    if identities & {"arch", "manjaro", "endeavouros"}:
        return "arch"
    return None


def _package_command(system: str) -> tuple[str, list[str], bool]:
    if system == "Darwin":
        brew = shutil.which("brew")
        if brew is None:
            raise OpsError("FFmpeg is unavailable and Homebrew was not found. Install Homebrew or configure DF_FFMPEG_BINARY and DF_FFPROBE_BINARY.")
        return "Homebrew", [brew, "install", "ffmpeg"], False
    if system != "Linux":
        raise OpsError(f"Automatic FFmpeg installation is unsupported on {system}. Configure DF_FFMPEG_BINARY and DF_FFPROBE_BINARY.")

    try:
        release = platform.freedesktop_os_release()
    except OSError:
        release = {}
    family = _linux_family(release)
    if family == "debian":
        manager = shutil.which("apt-get")
        if manager:
            return "apt-get", [manager, "install", "-y", "ffmpeg"], True
    elif family == "redhat":
        for name in ("dnf", "yum"):
            manager = shutil.which(name)
            if manager:
                return name, [manager, "install", "-y", "ffmpeg"], True
    elif family == "arch":
        manager = shutil.which("pacman")
        if manager:
            return "pacman", [manager, "-S", "--needed", "--noconfirm", "ffmpeg"], True

    label = family or release.get("PRETTY_NAME") or "Linux"
    raise OpsError(
        f"Cannot automatically install FFmpeg for {label}: the supported package manager was not found. "
        "Install FFmpeg and ffprobe with the system package manager or configure DF_FFMPEG_BINARY and DF_FFPROBE_BINARY."
    )


def _install(command: list[str], manager: str, *, needs_root: bool, log: Log) -> None:
    if needs_root and hasattr(os, "geteuid") and os.geteuid() != 0:
        sudo = shutil.which("sudo")
        if sudo is None:
            raise OpsError(
                f"Cannot install FFmpeg with {manager}: this user is not root and sudo is unavailable. "
                "Run the installer as root or install FFmpeg and ffprobe manually."
            )
        command = [sudo, *command]

    log(f"Installing FFmpeg with {manager}")
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=1800)
    except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
        raise OpsError(f"FFmpeg installation via {manager} could not run ({type(exc).__name__}).") from None
    if result.returncode == 0:
        return
    detail = (result.stderr or result.stdout or "no package manager output").strip()
    detail = detail[-1200:]
    hint = " Check that the repository providing FFmpeg is enabled." if manager in {"dnf", "yum"} else ""
    raise OpsError(
        f"FFmpeg installation via {manager} failed with exit status {result.returncode}.{hint} "
        f"Package manager output: {detail}"
    )


def ensure_ffmpeg(config: Settings, log: Log) -> None:
    """Verify configured media tools, installing system FFmpeg only when needed."""
    configured = {
        "FFmpeg": config.ffmpeg_binary,
        "ffprobe": config.ffprobe_binary,
    }
    results = {name: probe_tool(binary) for name, binary in configured.items()}
    if all(results.values()):
        for name, result in results.items():
            assert result is not None
            print(f"PASS {name}: {result[0]} ({result[1]})", flush=True)
        return

    # A failed explicit path is an operator choice, so leave it untouched and
    # ask for a correction instead of silently substituting a system binary.
    for name, default in (("FFmpeg", "ffmpeg"), ("ffprobe", "ffprobe")):
        binary = configured[name]
        if binary != default and results[name] is None:
            setting = "DF_FFMPEG_BINARY" if name == "FFmpeg" else "DF_FFPROBE_BINARY"
            raise OpsError(
                f"Configured {setting}={binary!r} is missing or failed its -version check. "
                "The custom binary path was preserved; correct it or unset the override before retrying."
            )

    manager, command, needs_root = _package_command(platform.system())
    try:
        _install(command, manager, needs_root=needs_root, log=log)
    except OpsError as primary_error:
        # Fedora's enabled distribution repositories may provide ffmpeg-free
        # instead of the full ffmpeg package. Use it as a source-aware fallback.
        try:
            release = platform.freedesktop_os_release() if platform.system() == "Linux" else {}
        except OSError:
            release = {}
        if release.get("ID", "").lower() != "fedora" or manager not in {"dnf", "yum"}:
            raise
        if "sudo is unavailable" in str(primary_error):
            raise
        try:
            _install([command[0], "install", "-y", "ffmpeg-free"], manager, needs_root=needs_root, log=log)
        except OpsError as fallback_error:
            raise OpsError(
                f"{primary_error} Fedora ffmpeg-free fallback failed: {fallback_error}"
            ) from None

    results = {name: probe_tool(binary) for name, binary in configured.items()}
    failed = [name for name, result in results.items() if result is None]
    if failed:
        settings = "DF_FFMPEG_BINARY" if "FFmpeg" in failed else "DF_FFPROBE_BINARY"
        if len(failed) == 2:
            settings = "DF_FFMPEG_BINARY and DF_FFPROBE_BINARY"
        raise OpsError(
            f"FFmpeg installation completed, but {' and '.join(failed)} failed its -version check. "
            f"Check the package installation and {settings}."
        )
    for name, result in results.items():
        assert result is not None
        print(f"PASS {name}: {result[0]} ({result[1]})", flush=True)
