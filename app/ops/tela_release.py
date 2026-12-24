"""Fetch Tela's installer from the pinned OSS source ZIP and mediate release downloads."""

from __future__ import annotations

import io
import json
import os
import re
import sys
import time
import zipfile
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app.ops import OpsError

REPOSITORY = "sfumato-ai/tela"
TELA_SOURCE_ARCHIVE = "https://leonsun.oss-cn-beijing.aliyuncs.com/tela-0.5.26.zip"
CLI_ARCHIVE_URL = re.compile(
    r"https://github\.com/sfumato-ai/tela/releases/(?:latest/download|download/v\d{1,4}\.\d{1,4}\.\d{1,4})/"
    r"(?:tela-linux-x86_64-cu\d{3}\.tar\.gz|tela-windows-x86_64-cu\d{3}\.zip)"
)
OSS_CLI_ARCHIVES = {
    "tela-linux-x86_64-cu128.tar.gz": (
        "https://leonsun.oss-cn-beijing.aliyuncs.com/tela-linux-x86_64-cu128.tar.gz"
    ),
    "tela-linux-x86_64-cu134.tar.gz": (
        "https://leonsun.oss-cn-beijing.aliyuncs.com/tela-linux-x86_64-cu134.tar.gz"
    ),
    "tela-windows-x86_64-cu128.zip": (
        "https://leonsun.oss-cn-beijing.aliyuncs.com/tela-windows-x86_64-cu128.zip"
    ),
    "tela-windows-x86_64-cu134.zip": (
        "https://leonsun.oss-cn-beijing.aliyuncs.com/tela-windows-x86_64-cu134.zip"
    ),
}
MAX_ARCHIVE_BYTES = 16 * 1024**3
OSS_CLI_ARCHIVE_VERSION = "v0.5.26"
MAX_SOURCE_ARCHIVE_BYTES = 256 * 1024**2


def _write_progress(state: str, downloaded: int = 0, total: int = 0) -> None:
    """Publish download state for the parent installer process to display."""
    target = os.environ.get("DRAMAFORGE_TELA_PROGRESS_FILE")
    if not target:
        return
    path = Path(target)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    try:
        temporary.write_text(
            json.dumps({"state": state, "downloaded": downloaded, "total": total}),
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        # Progress reporting must not interrupt a valid archive download.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def open_upstream(url: str) -> Any:
    return urlopen(Request(url, headers={"User-Agent": "DramaForge-Server/Tela-installer"}), timeout=15)


def read_upstream(url: str, subject: str, limit: int) -> bytes:
    for attempt in range(4):
        try:
            with open_upstream(url) as response:
                content: bytes = response.read(limit + 1)
            break
        except HTTPError as exc:
            if exc.code >= 500 and attempt < 3:
                print(f"WARN Tela {subject} returned HTTP {exc.code}; retrying ({attempt + 2}/4).", flush=True)
                time.sleep(2 * (attempt + 1))
                continue
            raise OpsError(f"Tela {subject} unavailable (HTTP {exc.code}).") from None
        except (OSError, HTTPException):
            if attempt < 3:
                print(f"WARN Tela {subject} request failed; retrying ({attempt + 2}/4).", flush=True)
                time.sleep(2 * (attempt + 1))
                continue
            raise OpsError(f"Network download failed for Tela {subject} after 4 attempts.") from None
    if len(content) > limit:
        raise OpsError(f"Tela {subject} exceeded its download size limit.")
    return content


def prepare_installer(directory: Path) -> Path:
    """Fetch the pinned Tela source ZIP from OSS and extract only its installer."""
    archive = read_upstream(TELA_SOURCE_ARCHIVE, "Tela v0.5.26 source ZIP", MAX_SOURCE_ARCHIVE_BYTES)
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            candidates = sorted(
                (item for item in source.infolist()
                 if not item.is_dir() and PurePosixPath(item.filename).name == "install.sh"
                 and item.file_size <= 128 * 1024),
                key=lambda item: (len(PurePosixPath(item.filename).parts), item.filename),
            )
            script = None
            for item in candidates:
                content = source.read(item)
                if content.startswith(b"#!/bin/sh") and b'REPO="sfumato-ai/tela"' in content:
                    script = content
                    break
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise OpsError("Tela v0.5.26 source ZIP is invalid or could not be read.") from exc
    if script is None:
        raise OpsError("Tela v0.5.26 source ZIP is missing the expected install.sh.")
    path = directory / "install.sh"
    path.write_bytes(script)
    return path


def _download_archive(url: str, path: Path, source: str) -> tuple[int, int]:
    filename = url.rsplit("/", 1)[-1]
    for attempt in range(4):
        size = 0
        total = 0
        _write_progress("connecting")
        try:
            with open_upstream(url) as response, path.open("xb") as stream:
                try:
                    total = int(response.headers.get("Content-Length", ""))
                except (AttributeError, TypeError, ValueError):
                    total = 0
                _write_progress("downloading", size, total)
                next_report = 32 * 1024**2
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > MAX_ARCHIVE_BYTES:
                        raise OpsError("Tela archive exceeded the 16 GiB download limit.")
                    stream.write(block)
                    _write_progress("downloading", size, total)
                    if size >= next_report:
                        downloaded_mib = size / 1024**2
                        if total > 0:
                            percent = min(100, round(size * 100 / total))
                            total_mib = total / 1024**2
                            print(
                                f"Tela CLI download: {downloaded_mib:.0f} / {total_mib:.0f} MiB ({percent}%)",
                                flush=True,
                            )
                        else:
                            print(f"Tela CLI download: {downloaded_mib:.0f} MiB received", flush=True)
                        next_report = size + 32 * 1024**2
            if size == 0:
                raise OpsError(f"{source} returned an empty Tela CLI archive.")
            _write_progress("complete", size, total)
            print(f"INFO Downloaded Tela CLI archive from {source} ({size} bytes).", flush=True)
            return size, total
        except HTTPError as exc:
            path.unlink(missing_ok=True)
            if exc.code >= 500 and attempt < 3:
                print(
                    f"WARN {source} returned HTTP {exc.code} for {filename}; retrying ({attempt + 2}/4).",
                    flush=True,
                )
                time.sleep(2 * (attempt + 1))
                continue
            raise OpsError(f"{source} could not provide {filename} (HTTP {exc.code}).") from None
        except (OSError, HTTPException):
            path.unlink(missing_ok=True)
            if attempt < 3:
                print(f"WARN {source} download interrupted; retrying ({attempt + 2}/4).", flush=True)
                time.sleep(2 * (attempt + 1))
                continue
            raise OpsError(f"{source} download or temporary storage failed after 4 attempts.") from None
        except OpsError:
            path.unlink(missing_ok=True)
            raise
    raise OpsError(f"{source} download failed after 4 attempts.")


def download_selected(args: list[str], directory: Path) -> None:
    """Prefer the configured Alibaba OSS mirror for Tela's official CLI assets."""
    urls = [arg for arg in args if arg.startswith("https://")]
    if len(urls) != 1 or CLI_ARCHIVE_URL.fullmatch(urls[0]) is None or args.count("-o") != 1:
        raise OpsError("Official installer requested an unrecognized release download.")
    output_index = args.index("-o") + 1
    if output_index == len(args):
        raise OpsError("Official installer omitted its archive destination.")
    path = Path(args[output_index])
    if not path.is_absolute() or not path.resolve().is_relative_to(directory.resolve()):
        raise OpsError("Official installer requested an archive path outside its temporary directory.")
    github_url = urls[0]
    filename = github_url.rsplit("/", 1)[-1]
    sources: list[tuple[str, str]] = []
    is_latest = "/releases/latest/download/" in github_url
    is_mirrored_version = f"/releases/download/{OSS_CLI_ARCHIVE_VERSION}/" in github_url
    mirror_url = OSS_CLI_ARCHIVES.get(filename) if (is_latest or is_mirrored_version) else None
    if mirror_url:
        sources.append((mirror_url, "Alibaba OSS mirror"))
    sources.append((github_url, "official GitHub Releases"))
    print(f"Downloading Tela CLI archive {filename}...", flush=True)
    for index, (url, source) in enumerate(sources):
        if index:
            print(f"INFO Falling back to {source}.", flush=True)
        try:
            _download_archive(url, path, source)
            return
        except OpsError as exc:
            if index == len(sources) - 1:
                raise
            print(f"WARN {source} failed: {exc}", flush=True)


if __name__ == "__main__":
    try:
        download_selected(sys.argv[1:], Path(os.environ["DRAMAFORGE_TELA_STAGE"]))
    except (KeyError, OSError, OpsError, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        raise SystemExit(1) from None
