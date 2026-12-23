from __future__ import annotations

import hashlib
import json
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


@pytest.mark.parametrize("requested", [None, "0.5.24", "0.6.1"])
def test_official_install_uses_requested_version_and_independent_prefix(
    tmp_path: Path, monkeypatch, requested: str | None,
) -> None:
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tela_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(tela_install.subprocess, "run", lambda *a, **k: nvidia_result())
    target_version = requested or "0.5.24"
    prefix = tmp_path / "isolated tela"
    created: list[Path] = []

    def fake_install(version: str, install_prefix: Path, settings: Settings):
        assert version == target_version
        assert install_prefix == prefix
        executable = fake_tela(install_prefix / "bin" / "tela", version)
        created.append(executable)
        report = {
            "version": version,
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
    assert result.version == target_version
    assert result.compatibility == ("Compatible" if target_version == "0.5.24" else "Incompatible")
    assert created and created[0].is_file()
    assert not (prefix / "TELA_MODELS").exists()


def test_automatic_install_defaults_to_pinned_version_and_tools_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tela_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(tela_install.subprocess, "run", lambda *a, **k: nvidia_result())
    called: list[tuple[str, Path]] = []

    def fake_install(version: str, prefix: Path, settings: Settings):
        called.append((version, prefix))
        executable = fake_tela(prefix / "bin" / "tela", version)
        return executable, {
            "version": version,
            "probes": {"help": {"ok": True}, "render_help": {"ok": True}},
        }

    monkeypatch.setattr(tela_install, "_run_official_installer", fake_install)
    result = tela_install.select(config(), args(gpu=True))

    assert called == [("0.5.24", tmp_path / "tools/tela")]
    assert result.installation == "Installed"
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


def test_official_installer_wrapper_isolated_and_publishes_only_after_validation(
    tmp_path: Path, monkeypatch,
) -> None:
    prefix = tmp_path / "tools" / "tela"

    def prepare(version: str, directory: Path) -> Path:
        assert version == "0.5.24"
        script = directory / "install.sh"
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        return script

    def run(command, *, cwd, env, **kwargs):
        assert command[0] == "/bin/sh"
        assert env["TELA_VERSION"] == "v0.5.24"
        assert env["TELA_INSTALL_DIR"] != str(prefix)
        assert env["TELA_OFFLINE"] == "1" and env["COMFYUI_MODELS"] == "off"
        assert Path(env["TELA_MODELS"]).is_dir()
        assert env["HOME"] == str(cwd / "home")
        fake_tela(Path(env["TELA_INSTALL_DIR"]) / "bin" / "tela")
        return subprocess.CompletedProcess(command, 0, "installed", "")

    monkeypatch.setattr(tela_release, "prepare_release", prepare)
    monkeypatch.setattr(tela_install.subprocess, "run", run)

    executable, report = tela_install._run_official_installer("0.5.24", prefix, config())

    assert executable == prefix / "bin/tela"
    assert executable.is_file()
    assert report["version"] == "0.5.24"
    assert not list(tmp_path.glob(".tela-install-*"))


def test_official_installer_failure_does_not_publish_partial_directory(tmp_path: Path, monkeypatch) -> None:
    prefix = tmp_path / "tools" / "tela"

    def prepare(version: str, directory: Path) -> Path:
        script = directory / "install.sh"
        script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        return script

    monkeypatch.setattr(tela_release, "prepare_release", prepare)
    monkeypatch.setattr(
        tela_install.subprocess, "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 42, "", "simulated failure"),
    )

    with pytest.raises(OpsError, match="exit code 42"):
        tela_install._run_official_installer("0.5.24", prefix, config())

    assert not prefix.exists()


def test_nonempty_existing_install_directory_is_never_overwritten(tmp_path: Path) -> None:
    prefix = tmp_path / "tools" / "tela"
    prefix.mkdir(parents=True)
    important = prefix / "operator-file"
    important.write_text("preserve", encoding="utf-8")

    with pytest.raises(OpsError, match="not empty"):
        tela_install._run_official_installer("0.5.24", prefix, config())

    assert important.read_text() == "preserve"


def test_release_download_is_allowlisted_and_verified(tmp_path: Path, monkeypatch) -> None:
    data = b"official tela archive fixture"
    url = "https://github.com/sfumato-ai/tela/releases/download/v0.5.24/tela-linux-x86_64-cu128.tar.gz"
    (tmp_path / "assets.json").write_text(json.dumps({url: {
        "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
    }}), encoding="utf-8")
    monkeypatch.setattr(tela_release, "open_upstream", lambda _: BytesIO(data))
    output = tmp_path / "archive.tar.gz"

    tela_release.download_selected(["--retry", "3", url, "-o", str(output)], tmp_path)

    assert output.read_bytes() == data
    with pytest.raises(OpsError, match="unrecognized release download"):
        tela_release.download_selected(["https://example.invalid/tela.tar.gz", "-o", str(tmp_path / "other")], tmp_path)


def test_official_release_network_failure_is_reported(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(tela_release, "open_upstream", lambda _: (_ for _ in ()).throw(URLError("offline")))

    with pytest.raises(OpsError, match="Network download failed"):
        tela_release.prepare_release("0.5.24", tmp_path)


def test_pinned_upstream_script_must_match_checksum(tmp_path: Path, monkeypatch) -> None:
    release = {
        "tag_name": "v0.5.24", "draft": False,
        "assets": [{
            "name": "tela-linux-x86_64-cu128.tar.gz", "size": 10,
            "digest": "sha256:" + "a" * 64,
            "browser_download_url": "https://github.com/sfumato-ai/tela/releases/download/v0.5.24/tela-linux-x86_64-cu128.tar.gz",
        }],
    }
    script = b"#!/bin/sh\necho changed\n"

    def read(url: str, subject: str, limit: int) -> bytes:
        if "api.github.com" in url:
            return json.dumps(release).encode()
        return script

    monkeypatch.setattr(tela_release, "read_upstream", read)

    with pytest.raises(OpsError, match="install.sh failed its pinned SHA-256"):
        tela_release.prepare_release("0.5.24", tmp_path)


def test_cuda_preflight_checks_official_driver_floor(monkeypatch) -> None:
    monkeypatch.setattr(tela_install.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tela_install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(tela_install.shutil, "which", lambda name, path=None: "/usr/bin/nvidia-smi")
    output = "Driver Version: 560.10 CUDA Version: 12.8\n"
    monkeypatch.setattr(
        tela_install.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(["nvidia-smi"], 0, output, ""),
    )

    with pytest.raises(OpsError, match="CUDA 12.8 / R570"):
        tela_install.nvidia_preflight("0.5.24")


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

