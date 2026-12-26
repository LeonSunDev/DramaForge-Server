"""Select, validate, and install Tela without touching model data."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.engines.base import EngineExecutionError
from app.engines.tela.capabilities import probe_cli
from app.engines.tela.command_builder import find_executable
from app.ops import OpsError
from app.ops.install import DEFAULT_TELA_VERSION

COMPATIBLE_VERSION = "0.5.24"
SUPPORTED_CLI_VERSIONS = frozenset({COMPATIBLE_VERSION, "0.5.26"})


@dataclass(frozen=True)
class TelaSelection:
    installation: str
    executable: Path | None
    version: str | None
    compatibility: str
    source: str
    reason: str | None = None
    driver: str | None = None
    gpu: str | None = None


def _version(value: Any) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(r"\d+\.\d+\.\d+", value) else None


def _managed_prefix(args: Any, version: str) -> Path:
    if args.tela_install_dir is not None:
        prefix = Path(args.tela_install_dir)
    else:
        prefix = Path("tools/tela" if version == DEFAULT_TELA_VERSION else f"tools/tela-v{version}")
    return (Path.cwd() / prefix).absolute() if not prefix.is_absolute() else prefix.absolute()


def _probe(config: Settings, executable: Path) -> dict[str, Any]:
    selected = config.tela.model_copy(update={"executable": str(executable)})
    return asyncio.run(probe_cli(selected, secrets=(config.api_key, str(Path.home()))))


def _check_candidate(config: Settings, candidate: str | Path) -> tuple[Path, dict[str, Any]] | None:
    try:
        requested = Path(candidate)
        if not requested.is_absolute() and ("/" in str(candidate) or "\\" in str(candidate)):
            requested = Path.cwd() / requested
        executable = find_executable(str(requested))
    except EngineExecutionError:
        return None
    try:
        report = _probe(config, executable)
    except (OSError, RuntimeError, ValueError):
        return None
    if _candidate_failure(report) is not None:
        return None
    return executable, report


def _compatibility(report: dict[str, Any]) -> str:
    return "Compatible" if report.get("version") in SUPPORTED_CLI_VERSIONS else "Incompatible"


def _supported_versions() -> str:
    return " or ".join(f"v{version}" for version in sorted(SUPPORTED_CLI_VERSIONS))


def _candidate_failure(report: dict[str, Any]) -> str | None:
    probes = report.get("probes", {})
    if _version(report.get("version")) is None:
        probe = probes.get("version", {})
        detail = f"exit={probe.get('exit_code')}, error={probe.get('error_code')}"
        snippet = str(probe.get("text", "")).strip().splitlines()
        if snippet:
            detail += f", output={snippet[-1][:180]}"
        return f"--version did not report a valid version ({detail})"
    for name, label in (("help", "--help"), ("render_help", "render --help")):
        probe = probes.get(name, {})
        if probe.get("ok"):
            continue
        detail = f"exit={probe.get('exit_code')}, error={probe.get('error_code')}"
        snippet = str(probe.get("text", "")).strip().splitlines()
        if snippet:
            detail += f", output={snippet[-1][:180]}"
        return f"{label} probe failed ({detail})"
    return None


def _emit_bytes(data: bytes, already_emitted: int) -> int:
    if len(data) > already_emitted:
        sys.stdout.write(data[already_emitted:].decode("utf-8", errors="replace"))
        sys.stdout.flush()
    return len(data)


def _download_status(path: Path) -> tuple[str, int, int] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        state = value["state"]
        downloaded = value["downloaded"]
        total = value["total"]
        if state not in {"connecting", "downloading", "complete"}:
            return None
        if not isinstance(downloaded, int) or not isinstance(total, int):
            return None
        return state, downloaded, total
    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
        return None


def _download_status_message(status: tuple[str, int, int]) -> str:
    state, downloaded, total = status
    if state == "connecting":
        return "INFO Tela CLI download: connecting to the download host."
    downloaded_mib = downloaded / 1024**2
    if total > 0:
        total_mib = total / 1024**2
        percent = min(100, round(downloaded * 100 / total))
        progress = f"{downloaded_mib:.1f} / {total_mib:.1f} MiB ({percent}%)"
    else:
        progress = f"{downloaded_mib:.1f} MiB received; server did not provide the total size"
    if state == "complete":
        return f"INFO Tela CLI download complete: {progress}. Installing and validating the CLI."
    return f"INFO Tela CLI download: {progress}."


def _run_with_progress(command: list[str], *, cwd: Path, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    except OSError as exc:
        raise OpsError(f"Tela source ZIP installer could not start ({type(exc).__name__}).") from None

    started = time.monotonic()
    emitted = 0
    progress_file = Path(env["DRAMAFORGE_TELA_PROGRESS_FILE"]) if env.get("DRAMAFORGE_TELA_PROGRESS_FILE") else None
    last_progress_message = ""
    last_progress_change = started
    last_status_notice = started
    while True:
        elapsed = time.monotonic() - started
        remaining = timeout - elapsed
        if remaining <= 0:
            process.kill()
            output, _ = process.communicate()
            _emit_bytes(output or b"", emitted)
            raise OpsError(f"Tela source ZIP installer timed out after {int(timeout)} seconds.")
        try:
            output, _ = process.communicate(timeout=min(5, remaining))
        except subprocess.TimeoutExpired as exc:
            current = _emit_bytes(exc.output or b"", emitted)
            if current != emitted:
                last_progress_change = time.monotonic()
            emitted = current
            status = _download_status(progress_file) if progress_file is not None else None
            message = _download_status_message(status) if status is not None else ""
            now = time.monotonic()
            if message and message != last_progress_message:
                print(message, flush=True)
                last_progress_message = message
                last_progress_change = now
            elif now - last_progress_change >= 60 and now - last_status_notice >= 60:
                if status is not None and status[0] == "complete":
                    print("INFO Tela CLI archive is downloaded; installer is extracting or validating it.", flush=True)
                elif status is not None:
                    print(f"WARN {message.removeprefix('INFO ')} No new download data for 60 seconds.", flush=True)
                else:
                    print("INFO Tela installer has not produced output for 60 seconds; waiting for the current step.", flush=True)
                last_status_notice = now
            continue
        output = output or b""
        _emit_bytes(output, emitted)
        return subprocess.CompletedProcess(command, process.returncode, output.decode("utf-8", errors="replace"), "")


def _candidates(config: Settings, args: Any) -> list[tuple[str, str | Path]]:
    candidates: list[tuple[str, str | Path]] = []
    if args.tela_bin is not None:
        candidates.append(("--tela-bin", args.tela_bin))
    candidates.extend((
        ("DF_TELA__EXECUTABLE", config.tela.executable),
        ("PATH", shutil.which("tela") or ""),
        ("$HOME/.local/bin/tela", Path.home() / ".local/bin/tela"),
        ("/usr/local/bin/tela", Path("/usr/local/bin/tela")),
        ("managed tools/tela", Path.cwd() / "tools/tela/bin/tela"),
        ("managed versioned tools directory", Path.cwd() / "tools" / f"tela-v{args.tela_version}" / "bin/tela")
        if args.tela_version else ("managed main installer directory", Path.cwd() / "tools/tela-main/bin/tela"),
    ))
    return [(source, value) for source, value in candidates if value]


def find_installed(config: Settings, args: Any) -> TelaSelection | None:
    # The default command name is a discovery placeholder on a fresh install.
    # Preserve an explicitly configured active executable as before.
    if config.tela.enabled and config.tela.executable != "tela":
        active = _check_candidate(config, config.tela.executable)
        if active is None:
            try:
                find_executable(config.tela.executable)
            except EngineExecutionError:
                pass  # A missing CLI can be installed or discovered below.
            else:
                raise OpsError(
                    "Tela is enabled but its configured executable failed version or render-help checks. "
                    "The active configuration was preserved; repair it before installation."
                )
        else:
            active_executable, active_report = active
            if args.tela_bin is not None:
                explicit = _check_candidate(config, args.tela_bin)
                if explicit is None or explicit[0] != active_executable:
                    raise OpsError(
                        "Tela is enabled. The installer will preserve its configured executable; "
                        "change the configuration explicitly to select another executable."
                    )
            return TelaSelection(
                "Reused", active_executable, str(active_report["version"]),
                _compatibility(active_report), "enabled configuration",
            )

    seen: set[str] = set()
    first_incompatible: TelaSelection | None = None
    for source, candidate in _candidates(config, args):
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        checked = _check_candidate(config, candidate)
        if checked is None:
            if source == "--tela-bin":
                raise OpsError(f"Explicit Tela path is missing, not executable, or failed version/help checks: {candidate}")
            continue
        executable, report = checked
        version = str(report["version"])
        compatibility = _compatibility(report)
        selection = TelaSelection("Reused", executable, version, compatibility, source)
        if source == "--tela-bin":
            if compatibility != "Compatible":
                raise OpsError(
                    f"Explicit Tela is v{version}; supported CLI versions are {_supported_versions()}. "
                    "Choose a compatible --tela-bin or request an isolated --install-tela installation."
                )
            return selection
        if compatibility == "Compatible":
            return selection
        if first_incompatible is None:
            first_incompatible = selection
    return first_incompatible


def nvidia_preflight(version: str) -> tuple[str, str, str]:
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise OpsError("Official Tela automatic GPU installation supports Linux x86_64 only.")
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        raise OpsError("nvidia-smi was not found. Install a supported NVIDIA driver or retry with --skip-tela.")
    try:
        result = subprocess.run(
            [nvidia_smi], capture_output=True, text=True, timeout=10, check=True,
            env={"PATH": os.environ.get("PATH", ""), "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise OpsError("nvidia-smi failed. Repair the NVIDIA driver or retry with --skip-tela.") from None
    driver_match = re.search(r"Driver Version:\s*([0-9.]+)", result.stdout)
    cuda_match = re.search(r"CUDA (?:UMD )?Version:\s*([0-9]+(?:\.[0-9]+)?)", result.stdout)
    if driver_match is None or cuda_match is None:
        raise OpsError("nvidia-smi did not report driver and CUDA compatibility versions.")
    driver = driver_match.group(1)
    cuda = tuple(int(part) for part in cuda_match.group(1).split("."))
    major_minor = (cuda[0], cuda[1] if len(cuda) > 1 else 0)
    if version == DEFAULT_TELA_VERSION or version in SUPPORTED_CLI_VERSIONS:
        # The upstream main installer selects cu134 for CUDA 13+ and cu128 for
        # CUDA 12.8+, based on nvidia-smi output.
        driver_parts = tuple(int(part) for part in driver.split("."))
        minimum_driver = 580 if major_minor >= (13, 0) else 570
        if major_minor < (12, 8) or driver_parts[0] < minimum_driver:
            minimum_cuda = "13.0 / R580" if minimum_driver == 580 else "12.8 / R570"
            raise OpsError(
                f"NVIDIA driver {driver} (CUDA {cuda_match.group(1)}) is below the official Tela installer "
                f"minimum (CUDA {minimum_cuda}). Update the driver or use --skip-tela."
            )
    gpu = "Not Available"
    name = re.search(r"(?m)^\s*\|\s*\d+\s+([^|]+?)\s+\|", result.stdout)
    if name:
        gpu = re.sub(r"\s+(?:On|Off)$", "", name.group(1)).strip()
    return driver, cuda_match.group(1), gpu


def _run_official_installer(version: str, prefix: Path, config: Settings) -> tuple[Path, dict[str, Any]]:
    from app.ops.tela_release import prepare_installer

    prefix.parent.mkdir(parents=True, exist_ok=True)
    if prefix.is_symlink() or (prefix.exists() and (not prefix.is_dir() or any(prefix.iterdir()))):
        raise OpsError(
            f"Tela install directory is not empty: {prefix}. Choose a new --tela-install-dir; existing files were preserved."
        )
    try:
        with tempfile.TemporaryDirectory(prefix=".tela-install-", dir=prefix.parent) as raw_work:
            work = Path(raw_work)
            metadata = work / "release"
            metadata.mkdir(mode=0o700)
            stage("Fetching Tela v0.5.26 source ZIP from Alibaba OSS")
            installer = prepare_installer(metadata)
            stage_prefix = work / "prefix"
            wrapper_bin = work / "bin"
            wrapper_bin.mkdir(mode=0o700)
            wrapper = wrapper_bin / "curl"
            wrapper.write_text(
                "#!/bin/sh\nexec \"$DRAMAFORGE_TELA_PYTHON\" -m app.ops.tela_release \"$@\"\n",
                encoding="utf-8",
            )
            wrapper.chmod(0o700)
            temporary_home = work / "home"
            temporary_home.mkdir(mode=0o700)
            environment = {
                key: value for key, value in os.environ.items()
                if key in {"http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY",
                           "SSL_CERT_FILE", "SSL_CERT_DIR"}
            }
            environment.update({
                "PATH": os.pathsep.join((str(wrapper_bin), "/usr/bin", "/bin")),
                "HOME": str(temporary_home), "XDG_CONFIG_HOME": str(work / "config"),
                "XDG_CACHE_HOME": str(work / "cache"), "TMPDIR": str(work),
                "TELA_VERSION": "latest" if version == DEFAULT_TELA_VERSION else f"v{version}",
                "TELA_INSTALL_DIR": str(stage_prefix),
                "TELA_OFFLINE": "1", "COMFYUI_MODELS": "off", "TELA_MODELS": str(work / "empty-models"),
                "DRAMAFORGE_TELA_STAGE": str(work), "DRAMAFORGE_TELA_PYTHON": sys.executable,
                "DRAMAFORGE_TELA_PROGRESS_FILE": str(work / "tela-progress.json"),
                "PYTHONPATH": str(Path.cwd()), "LC_ALL": "C",
            })
            (work / "empty-models").mkdir(mode=0o700)
            stage("Running Tela installer; download progress will appear below")
            completed = _run_with_progress(
                ["/bin/sh", str(installer)], cwd=work, env=environment, timeout=1800,
            )
            if completed.returncode:
                detail = (completed.stderr or completed.stdout).strip().splitlines()[-1:]
                suffix = f" Details: {detail[0][:240]}" if detail else ""
                raise OpsError(
                    f"Tela source ZIP installer failed with exit code {completed.returncode}.{suffix} "
                    "Use --skip-tela to install only the base service."
                )
            executable = stage_prefix / "bin/tela"
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise OpsError("Tela source ZIP installer exited successfully but did not create bin/tela.")
            try:
                report = _probe(config, executable)
            except (OSError, RuntimeError, ValueError) as exc:
                raise OpsError(
                    f"New Tela at {executable} could not complete CLI validation ({type(exc).__name__})."
                ) from None
            failure = _candidate_failure(report)
            if failure is not None:
                raise OpsError(f"New Tela at {executable} failed CLI validation: {failure}.")
            actual = str(report["version"])
            if version != DEFAULT_TELA_VERSION and actual != version:
                raise OpsError(f"Official Tela installer requested v{version} but installed v{actual}.")
            if prefix.exists():
                prefix.rmdir()
            stage_prefix.rename(prefix)
            return prefix / "bin/tela", report
    except (OSError, ValueError) as exc:
        if isinstance(exc, OpsError):
            raise
        raise OpsError(f"Tela {version} staging failed ({type(exc).__name__}).") from None


def select(config: Settings, args: Any, *, read_only: bool = False) -> TelaSelection:
    version = args.tela_version or DEFAULT_TELA_VERSION
    found = find_installed(config, args)
    requested_version_matches = found is not None and found.version == version
    if found is not None and found.compatibility == "Compatible" and (
        args.tela_version is None or requested_version_matches
    ):
        return found
    if read_only:
        if found is not None:
            return found
        return TelaSelection("Skipped", None, None, "Unverified", "check-only", "Read-only check does not install Tela")

    explicit_install = bool(args.install_tela or args.tela_version is not None)
    should_install = bool(args.gpu or explicit_install) and not args.skip_tela
    if not should_install:
        if found is not None:
            return found
        reason = "Tela was explicitly skipped" if args.skip_tela else "No Tela CLI passed executable, version, and render-help checks"
        return TelaSelection("Skipped", None, None, "Unverified", "none", reason)
    if platform.system() == "Darwin":
        if found is not None:
            return found
        if explicit_install:
            raise OpsError("Official Tela GPU installation is Linux x86_64 only; macOS CPU Mock development is available.")
        return TelaSelection("Skipped", None, None, "Unverified", "macOS", "GPU CLI installation is Linux-only; CPU Mock remains available")
    if found is not None and not explicit_install:
        raise OpsError(
            f"Installed Tela v{found.version} at {found.executable} is incompatible; supported CLI versions are "
            f"{_supported_versions()}. Existing binaries were left untouched. Use --install-tela for a separate "
            "compatible installation, or --skip-tela for base service setup."
        )

    driver, cuda, gpu = nvidia_preflight(version)
    prefix = _managed_prefix(args, version)
    if args.tela_install_dir is None and prefix.exists() and any(prefix.iterdir()):
        name = "tela-main" if version == DEFAULT_TELA_VERSION else f"tela-v{version}"
        prefix = Path.cwd() / "tools" / name
    stage("Downloading Tela source ZIP and CLI archive")
    try:
        executable, report = _run_official_installer(version, prefix, config)
    except OpsError as exc:
        raise OpsError(f"Tela Installation Failed: {exc} Use --skip-tela for base service setup.") from None
    actual = str(report["version"])
    return TelaSelection(
        "Installed", executable, actual, _compatibility(report), "Alibaba OSS v0.5.26 source ZIP",
        f"NVIDIA driver {driver}; reported CUDA {cuda}; GPU {gpu}", driver, gpu,
    )


def stage(message: str) -> None:
    print(f"==> {message}", flush=True)
