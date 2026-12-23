from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from app.ops import OpsError
from app.ops import ffmpeg_install as ffmpeg


@pytest.mark.parametrize(
    ("system", "release", "available", "expected"),
    [
        ("Linux", {"ID": "ubuntu"}, {"apt-get"}, ("apt-get", ["/bin/apt-get", "install", "-y", "ffmpeg"], True)),
        ("Linux", {"ID": "fedora"}, {"dnf", "yum"}, ("dnf", ["/bin/dnf", "install", "-y", "ffmpeg"], True)),
        ("Linux", {"ID": "rocky", "ID_LIKE": "rhel fedora"}, {"yum"}, ("yum", ["/bin/yum", "install", "-y", "ffmpeg"], True)),
        ("Linux", {"ID": "arch"}, {"pacman"}, ("pacman", ["/bin/pacman", "-S", "--needed", "--noconfirm", "ffmpeg"], True)),
        ("Darwin", {}, {"brew"}, ("Homebrew", ["/bin/brew", "install", "ffmpeg"], False)),
    ],
)
def test_package_manager_selection(monkeypatch, system, release, available, expected) -> None:
    monkeypatch.setattr(ffmpeg.platform, "system", lambda: system)
    monkeypatch.setattr(ffmpeg.platform, "freedesktop_os_release", lambda: release)
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: f"/bin/{name}" if name in available else None)
    assert ffmpeg._package_command(system) == expected


def test_ensure_skips_install_when_both_configured_tools_work(monkeypatch, capsys) -> None:
    calls = []
    monkeypatch.setattr(ffmpeg, "probe_tool", lambda name: (f"/opt/{name}", f"{name} version 7.0"))
    monkeypatch.setattr(ffmpeg, "_package_command", lambda _system: pytest.fail("should not install"))

    ffmpeg.ensure_ffmpeg(SimpleNamespace(ffmpeg_binary="ffmpeg", ffprobe_binary="ffprobe"), calls.append)

    assert calls == []
    output = capsys.readouterr().out
    assert "PASS FFmpeg: /opt/ffmpeg (ffmpeg version 7.0)" in output
    assert "PASS ffprobe: /opt/ffprobe (ffprobe version 7.0)" in output


def test_ensure_installs_once_then_reuses_verified_tools(monkeypatch) -> None:
    installed = False
    commands = []
    stages = []

    def probe(name: str):
        if installed:
            return f"/usr/bin/{name}", f"{name} version 7.0"
        return None if name == "ffprobe" else ("/usr/bin/ffmpeg", "ffmpeg version 7.0")

    def install(command, manager, *, needs_root, log):
        nonlocal installed
        assert (manager, command, needs_root) == ("apt-get", ["/usr/bin/apt-get", "install", "-y", "ffmpeg"], True)
        installed = True
        log("package manager called")
        commands.append(manager)

    monkeypatch.setattr(ffmpeg, "probe_tool", probe)
    monkeypatch.setattr(ffmpeg, "_package_command", lambda _: ("apt-get", ["/usr/bin/apt-get", "install", "-y", "ffmpeg"], True))
    monkeypatch.setattr(ffmpeg, "_install", install)
    config = SimpleNamespace(ffmpeg_binary="ffmpeg", ffprobe_binary="ffprobe")

    ffmpeg.ensure_ffmpeg(config, stages.append)
    ffmpeg.ensure_ffmpeg(config, stages.append)

    assert commands == ["apt-get"]
    assert stages == ["package manager called"]


def test_fedora_uses_ffmpeg_free_when_enabled_sources_lack_ffmpeg(monkeypatch) -> None:
    installed = False
    commands = []
    monkeypatch.setattr(ffmpeg.platform, "system", lambda: "Linux")
    monkeypatch.setattr(ffmpeg.platform, "freedesktop_os_release", lambda: {"ID": "fedora"})
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "dnf" else None)

    def probe(name: str):
        return (f"/usr/bin/{name}", f"{name} version 7.0") if installed else None

    def install(command, manager, *, needs_root, log):
        nonlocal installed
        assert manager == "dnf" and needs_root
        commands.append(command[-1])
        if command[-1] == "ffmpeg":
            raise OpsError("no match for argument: ffmpeg")
        installed = True

    monkeypatch.setattr(ffmpeg, "probe_tool", probe)
    monkeypatch.setattr(ffmpeg, "_install", install)

    ffmpeg.ensure_ffmpeg(SimpleNamespace(ffmpeg_binary="ffmpeg", ffprobe_binary="ffprobe"), lambda _: None)

    assert commands == ["ffmpeg", "ffmpeg-free"]


def test_failed_custom_binary_is_preserved_without_system_install(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg, "probe_tool", lambda name: None if name == "/custom/ffmpeg" else ("/usr/bin/ffprobe", "ffprobe version 7"))
    monkeypatch.setattr(ffmpeg, "_package_command", lambda _: pytest.fail("custom path must not be replaced"))

    with pytest.raises(OpsError, match="DF_FFMPEG_BINARY=.*custom binary path was preserved"):
        ffmpeg.ensure_ffmpeg(SimpleNamespace(ffmpeg_binary="/custom/ffmpeg", ffprobe_binary="ffprobe"), lambda _: None)


@pytest.mark.parametrize(("uid", "sudo_path", "expected"), [(0, None, ["/usr/bin/apt-get", "install", "-y", "ffmpeg"]), (1000, "/usr/bin/sudo", ["/usr/bin/sudo", "/usr/bin/apt-get", "install", "-y", "ffmpeg"])])
def test_install_uses_sudo_only_for_non_root(monkeypatch, uid, sudo_path, expected) -> None:
    invoked = []
    monkeypatch.setattr(ffmpeg.os, "geteuid", lambda: uid)
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: sudo_path if name == "sudo" else None)
    monkeypatch.setattr(ffmpeg.subprocess, "run", lambda command, **kwargs: invoked.append((command, kwargs)) or subprocess.CompletedProcess(command, 0, "", ""))

    ffmpeg._install(["/usr/bin/apt-get", "install", "-y", "ffmpeg"], "apt-get", needs_root=True, log=lambda _: None)

    assert invoked[0][0] == expected


def test_non_root_without_sudo_fails_explicitly(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda _: None)
    monkeypatch.setattr(ffmpeg.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("must not run without privilege"))

    with pytest.raises(OpsError, match="sudo is unavailable"):
        ffmpeg._install(["/usr/bin/apt-get", "install", "-y", "ffmpeg"], "apt-get", needs_root=True, log=lambda _: None)


def test_install_failure_reports_package_manager_output(monkeypatch) -> None:
    monkeypatch.setattr(ffmpeg.os, "geteuid", lambda: 0)
    monkeypatch.setattr(ffmpeg.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 100, "", "package unavailable"))

    with pytest.raises(OpsError, match="exit status 100.*package unavailable"):
        ffmpeg._install(["/usr/bin/dnf", "install", "-y", "ffmpeg"], "dnf", needs_root=True, log=lambda _: None)

