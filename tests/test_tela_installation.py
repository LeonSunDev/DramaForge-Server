from __future__ import annotations

import subprocess
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from app.config.settings import Settings
from app.ops import OpsError, tela_install, tela_release
from app.ops.install_runtime import persist_tela_executable


def fake_tela(path: Path, version: str = "0.5.24") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/sh\n"
        'case "$1 $2" in\n'
        '  "--help ") printf "tela commands:\\nrender\\ndoctor\\n" ;;\n'
        f'  "--version ") echo "tela v{version}" ;;\n'
        '  "render --help") echo "--prompt --ref --output" ;;\n'
        '  *) exit 87 ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    path.chmod(0o700)
    return path


def config(executable: str = "tela", *, enabled: bool = False) -> Settings:
    base = Settings()
    return base.model_copy(update={
        "api_key": "a" * 64,
        "tela": base.tela.model_copy(update={"executable": executable, "enabled": enabled}),
    })


def args(**updates: object) -> SimpleNamespace:
    values = {
        "tela_bin": None, "tela_version": None, "install_tela": False,
        "gpu": False, "skip_tela": False, "tela_install_dir": None,
    }
    values.update(updates)
    return SimpleNamespace(**values)


def nvidia_result() -> subprocess.CompletedProcess[str]:
    output = """| NVIDIA-SMI 570.86.10    Driver Version: 570.86.10    CUDA Version: 12.8 |
|   0  NVIDIA RTX 4090              On | 00000000:01:00.0 Off |
"""
    return subprocess.CompletedProcess(["nvidia-smi"], 0, output, "")


def test_existing_compatible_tela_is_reused_without_driver_check(tmp_path: Path, monkeypatch) -> None:
    executable = fake_tela(tmp_path / "existing" / "bin" / "tela")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name: None)
    monkeypatch.setattr(tela_install, "nvidia_preflight", lambda version: pytest.fail("unexpected GPU check"))

    result = tela_install.select(config(str(executable)), args(gpu=True))

    assert result.installation == "Reused"
    assert result.executable == executable
    assert result.version == "0.5.24"
    assert result.compatibility == "Compatible"


def test_detection_uses_explicit_path_before_config_and_path(tmp_path: Path, monkeypatch) -> None:
    explicit = fake_tela(tmp_path / "explicit" / "tela")
    config_path = fake_tela(tmp_path / "configured" / "tela")
    path_cli = fake_tela(tmp_path / "path" / "tela")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: str(path_cli))

    result = tela_install.find_installed(config(str(config_path)), args(tela_bin=str(explicit)))

    assert result is not None
    assert result.source == "--tela-bin"
    assert result.executable == explicit


def test_configured_path_is_checked_before_path_local_and_managed_candidates(tmp_path: Path, monkeypatch) -> None:
    configured = tmp_path / "configured" / "tela"
    checked: list[str] = []
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: "/path/tela")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))

    def probe(settings: Settings, candidate: str | Path):
        checked.append(str(candidate))
        if str(candidate) == str(configured):
            return Path(candidate), {
                "version": "0.5.24",
                "probes": {"help": {"ok": True}, "render_help": {"ok": True}},
            }
        return None

    monkeypatch.setattr(tela_install, "_check_candidate", probe)

    result = tela_install.find_installed(config(str(configured)), args())

    assert result is not None and result.source == "DF_TELA__EXECUTABLE"
    assert checked == [str(configured)]


def test_invalid_explicit_tela_path_is_an_error_not_a_fallback(tmp_path: Path, monkeypatch) -> None:
    fallback = fake_tela(tmp_path / "path" / "tela")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: str(fallback))

    with pytest.raises(OpsError, match="Explicit Tela path"):
        tela_install.find_installed(config(), args(tela_bin=str(tmp_path / "missing" / "tela")))


def test_incompatible_binary_is_preserved_and_requires_explicit_install(tmp_path: Path, monkeypatch) -> None:
    incompatible = fake_tela(tmp_path / "old" / "tela", "0.5.25")
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tela_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: None)
    before = incompatible.read_bytes()

    with pytest.raises(OpsError, match="incompatible.*v0.5.24"):
        tela_install.select(config(str(incompatible)), args(gpu=True))

    assert incompatible.read_bytes() == before


def test_tela_0526_is_accepted_as_a_supported_cli(tmp_path: Path, monkeypatch) -> None:
    executable = fake_tela(tmp_path / "tela-0.5.26", "0.5.26")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: None)

    result = tela_install.select(config(str(executable)), args(gpu=True))

    assert result.version == "0.5.26"
    assert result.compatibility == "Compatible"


@pytest.mark.parametrize(
    ("requested", "actual_version", "compatibility"),
    [
        (None, "0.5.24", "Compatible"),
        ("0.5.24", "0.5.24", "Compatible"),
        ("0.5.26", "0.5.26", "Compatible"),
        ("0.6.1", "0.6.1", "Incompatible"),
    ],
)
def test_official_install_uses_requested_version_and_independent_prefix(
    tmp_path: Path, monkeypatch, requested: str | None, actual_version: str, compatibility: str,
) -> None:
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tela_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(tela_install.subprocess, "run", lambda *a, **k: nvidia_result())
    target_version = requested or "latest"
    prefix = tmp_path / "isolated tela"
    created: list[Path] = []

    def fake_install(version: str, install_prefix: Path, settings: Settings):
        assert version == target_version
        assert install_prefix == prefix
        executable = fake_tela(install_prefix / "bin" / "tela", actual_version)
        created.append(executable)
        report = {
            "version": actual_version,
            "probes": {"help": {"ok": True}, "render_help": {"ok": True}},
        }
        return executable, report

    monkeypatch.setattr(tela_install, "_run_official_installer", fake_install)
    options = args(
        gpu=True, install_tela=requested == "0.6.1", tela_version=requested,
        tela_install_dir=prefix,
    )

    result = tela_install.select(config(), options)

    assert result.installation == "Installed"
    assert result.executable == prefix / "bin/tela"
    assert result.version == actual_version
    assert result.compatibility == compatibility
    assert created and created[0].is_file()
    assert not (prefix / "TELA_MODELS").exists()


def test_automatic_install_defaults_to_latest_main_installer_and_tools_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tela_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(tela_install.subprocess, "run", lambda *a, **k: nvidia_result())
    called: list[tuple[str, Path]] = []

    def fake_install(version: str, prefix: Path, settings: Settings):
        called.append((version, prefix))
        executable = fake_tela(prefix / "bin" / "tela", "0.6.1")
        return executable, {
            "version": "0.6.1",
            "probes": {"help": {"ok": True}, "render_help": {"ok": True}},
        }

    monkeypatch.setattr(tela_install, "_run_official_installer", fake_install)
    result = tela_install.select(config(), args(gpu=True))

    assert called == [("latest", tmp_path / "tools/tela")]
    assert result.installation == "Installed"
    assert result.version == "0.6.1" and result.compatibility == "Incompatible"
    assert result.driver == "570.86.10"
    assert result.gpu == "NVIDIA RTX 4090"


def test_mac_gpu_install_skips_and_cpu_development_continues(monkeypatch) -> None:
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(tela_install, "nvidia_preflight", lambda version: pytest.fail("unexpected NVIDIA probe"))

    result = tela_install.select(config(), args(gpu=True))

    assert result.installation == "Skipped"
    assert result.source == "macOS"
    assert "CPU Mock" in result.reason


def test_skip_and_read_only_check_never_download_or_configure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(tela_install, "nvidia_preflight", lambda version: pytest.fail("unexpected download preflight"))
    monkeypatch.setattr(
        tela_install, "_run_official_installer", lambda *a: pytest.fail("unexpected official installer"),
    )

    skipped = tela_install.select(config(), args(gpu=True, skip_tela=True))
    checked = tela_install.select(config(), args(gpu=True), read_only=True)

    assert skipped.installation == checked.installation == "Skipped"
    assert not (tmp_path / "tools").exists()
    assert not (tmp_path / ".env").exists()


def test_read_only_check_reports_incompatible_cli_without_installing(tmp_path: Path, monkeypatch) -> None:
    installed = fake_tela(tmp_path / "existing/tela", "0.5.25")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(tela_install, "nvidia_preflight", lambda version: pytest.fail("check attempted GPU preflight"))
    monkeypatch.setattr(
        tela_install, "_run_official_installer", lambda *a: pytest.fail("check attempted Tela installation"),
    )

    result = tela_install.select(config(str(installed)), args(gpu=True), read_only=True)

    assert result.installation == "Reused"
    assert result.version == "0.5.25"
    assert result.compatibility == "Incompatible"


@pytest.mark.parametrize(("requested", "expected_setting"), [("latest", "latest"), ("0.5.24", "v0.5.24")])
def test_main_installer_wrapper_isolated_and_publishes_only_after_validation(
    tmp_path: Path, monkeypatch, requested: str, expected_setting: str,
) -> None:
    prefix = tmp_path / "tools" / "tela"

    def prepare(directory: Path) -> Path:
        script = directory / "install.sh"
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        return script

    def run(command, *, cwd, env, timeout):
        assert command[0] == "/bin/sh"
        assert env["TELA_VERSION"] == expected_setting
        assert env["TELA_INSTALL_DIR"] != str(prefix)
        assert env["TELA_OFFLINE"] == "1" and env["COMFYUI_MODELS"] == "off"
        assert Path(env["DRAMAFORGE_TELA_STAGE"]) == cwd
        assert Path(env["TELA_MODELS"]).is_dir()
        assert env["HOME"] == str(cwd / "home")
        assert timeout == 1800
        fake_tela(Path(env["TELA_INSTALL_DIR"]) / "bin" / "tela")
        return subprocess.CompletedProcess(command, 0, "installed", "")

    monkeypatch.setattr(tela_release, "prepare_installer", prepare)
    monkeypatch.setattr(tela_install, "_run_with_progress", run)

    executable, report = tela_install._run_official_installer(requested, prefix, config())

    assert executable == prefix / "bin/tela"
    assert executable.is_file()
    assert report["version"] == "0.5.24"
    assert not list(tmp_path.glob(".tela-install-*"))


def test_official_installer_failure_does_not_publish_partial_directory(tmp_path: Path, monkeypatch) -> None:
    prefix = tmp_path / "tools" / "tela"

    def prepare(directory: Path) -> Path:
        script = directory / "install.sh"
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        return script

    monkeypatch.setattr(tela_release, "prepare_installer", prepare)
    monkeypatch.setattr(
        tela_install, "_run_with_progress",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 42, "simulated failure", ""),
    )

    with pytest.raises(OpsError, match="exit code 42"):
        tela_install._run_official_installer("latest", prefix, config())

    assert not prefix.exists()


def test_candidate_failure_names_the_exact_failed_cli_probe() -> None:
    report = {
        "version": "0.5.24",
        "probes": {
            "help": {"ok": True},
            "render_help": {"ok": False, "exit_code": 2, "error_code": None, "text": "[stderr] invalid args"},
        },
    }

    failure = tela_install._candidate_failure(report)

    assert failure == "render --help probe failed (exit=2, error=None, output=[stderr] invalid args)"


def test_running_installer_streams_partial_output_and_download_progress(monkeypatch, capsys, tmp_path: Path) -> None:
    class FakeProcess:
        returncode = None

        def __init__(self, command, **kwargs) -> None:
            self.command = command
            self.calls = 0
            self.progress_file = Path(kwargs["env"]["DRAMAFORGE_TELA_PROGRESS_FILE"])

        def communicate(self, timeout):
            self.calls += 1
            if self.calls <= 2:
                downloaded, total = (
                    (2097152, 8388608) if self.calls == 1 else (3145728, 0)
                )
                self.progress_file.write_text(
                    f'{{"state":"downloading","downloaded":{downloaded},"total":{total}}}',
                    encoding="utf-8",
                )
                raise subprocess.TimeoutExpired(self.command, timeout, output=b"Downloading Tela archive\n")
            self.returncode = 0
            return b"Downloading Tela archive\nDownload complete\n", None

        def kill(self) -> None:
            self.returncode = -9

    monkeypatch.setattr(tela_install.subprocess, "Popen", FakeProcess)

    result = tela_install._run_with_progress(
        ["/bin/sh", "installer.sh"],
        cwd=tmp_path,
        env={"DRAMAFORGE_TELA_PROGRESS_FILE": str(tmp_path / "progress.json")},
        timeout=1800,
    )

    assert result.returncode == 0
    assert result.stdout == "Downloading Tela archive\nDownload complete\n"
    output = capsys.readouterr().out
    assert "Downloading Tela archive" in output and "Download complete" in output
    assert "Tela CLI download: 2.0 / 8.0 MiB (25%)" in output
    assert "Tela CLI download: 3.0 MiB received; server did not provide the total size" in output
    assert "still working" not in output


def test_nonempty_existing_install_directory_is_never_overwritten(tmp_path: Path) -> None:
    prefix = tmp_path / "tools" / "tela"
    prefix.mkdir(parents=True)
    important = prefix / "operator-file"
    important.write_text("preserve", encoding="utf-8")

    with pytest.raises(OpsError, match="not empty"):
        tela_install._run_official_installer("0.5.24", prefix, config())

    assert important.read_text() == "preserve"


def test_latest_release_download_is_allowlisted(tmp_path: Path, monkeypatch) -> None:
    data = b"official tela archive fixture"
    url = "https://github.com/sfumato-ai/tela/releases/latest/download/tela-linux-x86_64-cu128.tar.gz"
    seen = []

    def open_download(download_url: str):
        seen.append(download_url)
        return BytesIO(data)

    monkeypatch.setattr(tela_release, "open_upstream", open_download)
    output = tmp_path / "archive.tar.gz"

    tela_release.download_selected(["--retry", "3", url, "-o", str(output)], tmp_path)

    assert output.read_bytes() == data
    assert seen == [tela_release.OSS_CLI_ARCHIVES["tela-linux-x86_64-cu128.tar.gz"]]
    with pytest.raises(OpsError, match="unrecognized release download"):
        tela_release.download_selected(["https://example.invalid/tela.tar.gz", "-o", str(tmp_path / "other")], tmp_path)


def test_cu134_release_download_uses_oss_mirror(tmp_path: Path, monkeypatch) -> None:
    data = b"official tela archive fixture"
    github_url = "https://github.com/sfumato-ai/tela/releases/download/v0.5.24/tela-linux-x86_64-cu134.tar.gz"
    seen = []

    def open_download(url: str):
        seen.append(url)
        return BytesIO(data)

    monkeypatch.setattr(tela_release, "open_upstream", open_download)

    tela_release.download_selected([github_url, "-o", str(tmp_path / "archive.tar.gz")], tmp_path)

    assert seen == [tela_release.OSS_CLI_ARCHIVES["tela-linux-x86_64-cu134.tar.gz"]]


def test_non_mirrored_version_uses_github_directly(tmp_path: Path, monkeypatch) -> None:
    data = b"official tela archive fixture"
    github_url = "https://github.com/sfumato-ai/tela/releases/download/v0.5.25/tela-linux-x86_64-cu128.tar.gz"
    seen = []

    def open_download(url: str):
        seen.append(url)
        return BytesIO(data)

    monkeypatch.setattr(tela_release, "open_upstream", open_download)

    tela_release.download_selected([github_url, "-o", str(tmp_path / "archive.tar.gz")], tmp_path)

    assert seen == [github_url]


def test_latest_release_download_publishes_live_progress(tmp_path: Path, monkeypatch) -> None:
    data = b"official tela archive fixture"
    url = "https://github.com/sfumato-ai/tela/releases/latest/download/tela-linux-x86_64-cu128.tar.gz"
    progress_file = tmp_path / "progress.json"
    monkeypatch.setenv("DRAMAFORGE_TELA_PROGRESS_FILE", str(progress_file))
    monkeypatch.setattr(tela_release, "open_upstream", lambda _: BytesIO(data))

    tela_release.download_selected([url, "-o", str(tmp_path / "archive.tar.gz")], tmp_path)

    assert progress_file.read_text(encoding="utf-8") == '{"state": "complete", "downloaded": 29, "total": 0}'


def test_oss_release_download_retries_network_failures(tmp_path: Path, monkeypatch) -> None:
    data = b"official tela archive fixture"
    url = "https://github.com/sfumato-ai/tela/releases/latest/download/tela-linux-x86_64-cu128.tar.gz"
    calls = []

    def open_download(_url: str):
        calls.append(_url)
        if len(calls) == 1:
            raise URLError("temporary failure")
        return BytesIO(data)

    monkeypatch.setattr(tela_release, "open_upstream", open_download)
    monkeypatch.setattr(tela_release.time, "sleep", lambda _: None)
    output = tmp_path / "archive.tar.gz"

    tela_release.download_selected([url, "-o", str(output)], tmp_path)

    mirror_url = tela_release.OSS_CLI_ARCHIVES["tela-linux-x86_64-cu128.tar.gz"]
    assert calls == [mirror_url, mirror_url]
    assert output.read_bytes() == data


def test_oss_download_failure_falls_back_to_github(tmp_path: Path, monkeypatch) -> None:
    data = b"official tela archive fixture"
    github_url = "https://github.com/sfumato-ai/tela/releases/latest/download/tela-linux-x86_64-cu128.tar.gz"
    mirror_url = tela_release.OSS_CLI_ARCHIVES["tela-linux-x86_64-cu128.tar.gz"]
    calls = []

    def open_download(url: str):
        calls.append(url)
        if url == mirror_url:
            raise URLError("temporary mirror failure")
        return BytesIO(data)

    monkeypatch.setattr(tela_release, "open_upstream", open_download)
    monkeypatch.setattr(tela_release.time, "sleep", lambda _: None)
    output = tmp_path / "archive.tar.gz"

    tela_release.download_selected([github_url, "-o", str(output)], tmp_path)

    assert calls == [mirror_url, mirror_url, mirror_url, mirror_url, github_url]
    assert output.read_bytes() == data


def test_latest_release_download_stays_inside_installer_workspace(tmp_path: Path, monkeypatch) -> None:
    url = "https://github.com/sfumato-ai/tela/releases/latest/download/tela-linux-x86_64-cu128.tar.gz"
    monkeypatch.setattr(tela_release, "open_upstream", lambda _: BytesIO(b"archive"))

    with pytest.raises(OpsError, match="outside its temporary directory"):
        tela_release.download_selected([url, "-o", str(tmp_path.parent / "outside.tar.gz")], tmp_path)


def test_main_installer_network_failure_is_reported(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(tela_release, "open_upstream", lambda _: (_ for _ in ()).throw(URLError("offline")))
    monkeypatch.setattr(tela_release.time, "sleep", lambda _: None)

    with pytest.raises(OpsError, match="Network download failed"):
        tela_release.prepare_installer(tmp_path)


def test_main_installer_fetch_retries_temporary_network_failure(monkeypatch, tmp_path: Path) -> None:
    script = b'#!/bin/sh\nREPO="sfumato-ai/tela"\n'
    calls = []

    def open_installer(_url: str):
        calls.append(True)
        if len(calls) == 1:
            raise URLError("temporary failure")
        return BytesIO(script)

    monkeypatch.setattr(tela_release, "open_upstream", open_installer)
    monkeypatch.setattr(tela_release.time, "sleep", lambda _: None)

    installer = tela_release.prepare_installer(tmp_path)

    assert len(calls) == 2 and installer.read_bytes() == script


def test_main_installer_falls_back_to_github_when_gitee_is_unavailable(monkeypatch, tmp_path: Path) -> None:
    script = b'#!/bin/sh\nREPO="sfumato-ai/tela"\n'
    seen = []

    def read(url: str, subject: str, limit: int) -> bytes:
        seen.append(url)
        if url == tela_release.MAIN_INSTALLER:
            raise OpsError("Gitee network unavailable")
        return script

    monkeypatch.setattr(tela_release, "read_upstream", read)

    installer = tela_release.prepare_installer(tmp_path)

    assert seen == [tela_release.MAIN_INSTALLER, tela_release.OFFICIAL_MAIN_INSTALLER]
    assert installer.read_bytes() == script


def test_main_installer_is_fetched_from_gitee_main_branch(tmp_path: Path, monkeypatch) -> None:
    script = b'#!/bin/sh\nREPO="sfumato-ai/tela"\n'
    seen = []

    def read(url: str, subject: str, limit: int) -> bytes:
        seen.append((url, subject, limit))
        return script

    monkeypatch.setattr(tela_release, "read_upstream", read)

    installer = tela_release.prepare_installer(tmp_path)

    assert seen == [(tela_release.MAIN_INSTALLER, "Gitee main branch install.sh", 128 * 1024)]
    assert installer.read_bytes() == script


def test_main_installer_rejects_unexpected_repository(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tela_release, "read_upstream", lambda *_: b'#!/bin/sh\nREPO="someone/else"\n')

    with pytest.raises(OpsError, match="unexpected format or repository"):
        tela_release.prepare_installer(tmp_path)


@pytest.mark.parametrize("version", ["0.5.24", "0.5.26"])
def test_cuda_preflight_checks_official_driver_floor(monkeypatch, version: str) -> None:
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tela_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: "/usr/bin/nvidia-smi")
    output = "Driver Version: 560.10 CUDA Version: 12.8\n"
    monkeypatch.setattr(
        tela_install.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(["nvidia-smi"], 0, output, ""),
    )

    with pytest.raises(OpsError, match="CUDA 12.8 / R570"):
        tela_install.nvidia_preflight(version)


def test_installed_managed_cli_is_reused_on_repeat(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    executable = fake_tela(tmp_path / "tools/tela/bin/tela")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Linux")

    result = tela_install.select(config(), args(gpu=True))

    assert result.installation == "Reused"
    assert result.executable == executable
    assert result.version == "0.5.24"


def test_confirmed_absolute_path_is_saved_without_replacing_unrelated_env_values(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DF_TELA__EXECUTABLE", raising=False)
    monkeypatch.delenv("DF_TELA", raising=False)
    executable = fake_tela(tmp_path / "tools/tela/bin/tela")
    env = tmp_path / ".env"
    env.write_text("# operator comment\nDF_API_KEY=" + "b" * 64 + "\nDF_TELA__EXECUTABLE=tela\n", encoding="utf-8")

    selected = persist_tela_executable(config(), executable)

    assert selected.tela.executable == str(executable)
    assert env.read_text().startswith("# operator comment\n")
    assert "DF_API_KEY=" + "b" * 64 in env.read_text()
    assert f"DF_TELA__EXECUTABLE='{executable}'" in env.read_text()
    assert env.stat().st_mode & 0o777 == 0o600


def test_enabled_tela_configuration_and_verification_are_not_replaced(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    active = fake_tela(tmp_path / "active/tela")
    replacement = fake_tela(tmp_path / "new/tela")
    env = tmp_path / ".env"
    env.write_text("# existing active configuration\n", encoding="utf-8")
    before = env.read_bytes()

    selected = persist_tela_executable(config(str(active), enabled=True), replacement)

    assert selected.tela.executable == str(active)
    assert env.read_bytes() == before


def test_default_enabled_tela_can_discover_and_save_managed_executable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: None)
    managed = fake_tela(tmp_path / "tools/tela/bin/tela")
    settings = config()
    settings.tela.enabled = True
    assert settings.tela.executable == "tela"

    selected = tela_install.find_installed(settings, args())
    assert selected is not None and selected.executable == managed
    updated = persist_tela_executable(settings, managed)
    assert updated.tela.enabled and updated.tela.executable == str(managed)

