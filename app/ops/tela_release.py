"""Fetch Tela's main installer and mediate its official release download."""

from __future__ import annotations

import os
import re
import sys
import time
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app.ops import OpsError

REPOSITORY = "sfumato-ai/tela"
MAIN_INSTALLER = f"https://raw.githubusercontent.com/{REPOSITORY}/main/install.sh"
CLI_ARCHIVE_URL = re.compile(
    r"https://github\.com/sfumato-ai/tela/releases/(?:latest/download|download/v\d{1,4}\.\d{1,4}\.\d{1,4})/"
    r"tela-linux-x86_64-cu\d{3}\.tar\.gz"
)
MAX_ARCHIVE_BYTES = 16 * 1024**3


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
            raise OpsError(f"Official Tela {subject} unavailable (HTTP {exc.code}).") from None
        except (OSError, HTTPException):
            if attempt < 3:
                print(f"WARN Tela {subject} request failed; retrying ({attempt + 2}/4).", flush=True)
                time.sleep(2 * (attempt + 1))
                continue
            raise OpsError(f"Network download failed for official Tela {subject} after 4 attempts.") from None
    if len(content) > limit:
        raise OpsError(f"Official Tela {subject} exceeded its download size limit.")
    return content


def prepare_installer(directory: Path) -> Path:
    """Fetch Tela's recommended installer from the main branch, not release metadata."""
    script = read_upstream(MAIN_INSTALLER, "main branch install.sh", 128 * 1024)
    if not script.startswith(b"#!/bin/sh") or b'REPO="sfumato-ai/tela"' not in script:
        raise OpsError("Official Tela main branch install.sh has an unexpected format or repository.")
    path = directory / "install.sh"
    path.write_bytes(script)
    return path


def download_selected(args: list[str], directory: Path) -> None:
    """Serve the upstream curl call, restricted to Tela's official CLI assets."""
    urls = [arg for arg in args if arg.startswith("https://")]
    if len(urls) != 1 or CLI_ARCHIVE_URL.fullmatch(urls[0]) is None or args.count("-o") != 1:
        raise OpsError("Official installer requested an unrecognized release download.")
    output_index = args.index("-o") + 1
    if output_index == len(args):
        raise OpsError("Official installer omitted its archive destination.")
    path = Path(args[output_index])
    if not path.is_absolute() or not path.resolve().is_relative_to(directory.resolve()):
        raise OpsError("Official installer requested an archive path outside its temporary directory.")
    url = urls[0]
    print(f"Downloading Tela CLI archive {url.rsplit('/', 1)[-1]}...", flush=True)
    size = 0
    for attempt in range(4):
        size = 0
        try:
            with open_upstream(url) as response, path.open("xb") as stream:
                try:
                    total = int(response.headers.get("Content-Length", ""))
                except (AttributeError, TypeError, ValueError):
                    total = 0
                next_report = 32 * 1024**2
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > MAX_ARCHIVE_BYTES:
                        raise OpsError("Tela archive exceeded the 16 GiB download limit.")
                    stream.write(block)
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
            break
        except HTTPError as exc:
            path.unlink(missing_ok=True)
            if exc.code >= 500 and attempt < 3:
                print(f"WARN Tela CLI download returned HTTP {exc.code}; retrying ({attempt + 2}/4).", flush=True)
                time.sleep(2 * (attempt + 1))
                continue
            raise OpsError(f"Official Tela CLI archive could not be downloaded (HTTP {exc.code}).") from None
        except (OSError, HTTPException):
            path.unlink(missing_ok=True)
            if attempt < 3:
                print(f"WARN Tela CLI download interrupted; retrying ({attempt + 2}/4).", flush=True)
                time.sleep(2 * (attempt + 1))
                continue
            raise OpsError("Network download or temporary storage failed for the Tela CLI archive after 4 attempts.") from None
    if size == 0:
        raise OpsError("Official Tela CLI archive was empty.")
    print(f"INFO Downloaded official Tela CLI archive ({size} bytes).")


if __name__ == "__main__":
    try:
        download_selected(sys.argv[1:], Path(os.environ["DRAMAFORGE_TELA_STAGE"]))
    except (KeyError, OSError, OpsError, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        raise SystemExit(1) from None
