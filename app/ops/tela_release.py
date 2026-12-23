"""Fetch tagged Tela release material and verify the archive selected by upstream."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app.ops import OpsError
from app.ops.install import DEFAULT_TELA_VERSION

REPOSITORY = "sfumato-ai/tela"
# SHA-256 of the official install.sh at the project's supported Tela tag.
DEFAULT_INSTALLER_SHA256 = "5e14b2ccc3e1d882f48f10f478c4a1eb896c4a74d625c20d6bae2c9d77dedb3c"
CLI_ARCHIVE = re.compile(r"tela-linux-x86_64(?:-[a-z0-9]+)?\.tar\.gz")
SHA256 = re.compile(r"[0-9a-f]{64}")


def open_upstream(url: str) -> Any:
    return urlopen(Request(url, headers={"User-Agent": "DramaForge-Server/Tela-installer"}), timeout=30)


def read_upstream(url: str, subject: str, limit: int) -> bytes:
    try:
        with open_upstream(url) as response:
            content: bytes = response.read(limit + 1)
    except HTTPError as exc:
        raise OpsError(f"Official Tela {subject} unavailable (HTTP {exc.code}).") from None
    except (OSError, HTTPException):
        raise OpsError(f"Network download failed for official Tela {subject}.") from None
    if len(content) > limit:
        raise OpsError(f"Official Tela {subject} exceeded its metadata size limit.")
    return content


def asset_digest(asset: dict[str, Any]) -> str | None:
    digest = str(asset.get("digest", "")).removeprefix("sha256:")
    return digest if SHA256.fullmatch(digest) else None


def prepare_release(version: str, directory: Path) -> Path:
    tag = f"v{version}"
    releases = f"https://github.com/{REPOSITORY}/releases/download/{tag}"
    metadata = read_upstream(
        f"https://api.github.com/repos/{REPOSITORY}/releases/tags/{tag}", f"{tag} release metadata", 1024 * 1024,
    )
    try:
        release = json.loads(metadata)
        if release["tag_name"] != tag or release.get("draft"):
            raise ValueError
        assets = {
            entry["name"]: entry for entry in release["assets"]
            if entry["browser_download_url"] == f"{releases}/{entry['name']}"
        }
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise OpsError(f"Invalid official Tela release metadata for {tag}.") from exc

    archives = {name: asset for name, asset in assets.items() if CLI_ARCHIVE.fullmatch(name)}
    if not archives:
        raise OpsError(f"Tela {tag} has no official Linux x86_64 CLI archives.")
    missing_digests = any(asset_digest(asset) is None for asset in archives.values())
    checksums: dict[str, str] = {}
    if missing_digests and (manifest := assets.get("SHA256SUMS.txt")) is not None:
        raw = read_upstream(manifest["browser_download_url"], f"{tag} SHA-256 manifest", 128 * 1024)
        if (digest := asset_digest(manifest)) and hashlib.sha256(raw).hexdigest() != digest:
            raise OpsError("Official Tela SHA-256 manifest failed integrity verification.")
        for line in raw.decode("ascii", errors="replace").splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and SHA256.fullmatch(parts[0]):
                checksums[parts[1].lstrip("*").removeprefix("./")] = parts[0]

    allowed = {
        asset["browser_download_url"]: {"size": asset["size"], "sha256": asset_digest(asset) or checksums.get(name)}
        for name, asset in archives.items() if isinstance(asset.get("size"), int) and asset["size"] > 0
    }
    if not allowed:
        raise OpsError(f"Tela {tag} did not publish valid CLI archive metadata.")

    script = read_upstream(
        f"https://raw.githubusercontent.com/{REPOSITORY}/{tag}/install.sh", f"{tag} tagged install.sh", 128 * 1024,
    )
    if not script.startswith(b"#!/bin/"):
        raise OpsError(f"Official Tela {tag} install.sh has an unexpected format.")
    if version == DEFAULT_TELA_VERSION and hashlib.sha256(script).hexdigest() != DEFAULT_INSTALLER_SHA256:
        raise OpsError(f"Official Tela {tag} install.sh failed its pinned SHA-256 check.")
    path = directory / "install.sh"
    path.write_bytes(script)
    (directory / "assets.json").write_text(json.dumps(allowed), encoding="utf-8")
    return path


def download_selected(args: list[str], directory: Path) -> None:
    """Serve upstream's curl invocation using only official release assets."""
    allowed = json.loads((directory / "assets.json").read_text(encoding="utf-8"))
    urls = [arg for arg in args if arg.startswith("https://")]
    if len(urls) != 1 or urls[0] not in allowed or args.count("-o") != 1:
        raise OpsError("Official installer requested an unrecognized release download.")
    output_index = args.index("-o") + 1
    if output_index == len(args):
        raise OpsError("Official installer omitted its archive destination.")
    path = Path(args[output_index])
    if not path.is_absolute() or not path.resolve().is_relative_to(directory.resolve()):
        raise OpsError("Official installer requested an archive path outside its temporary directory.")
    url = urls[0]
    metadata = allowed[url]
    checksum = hashlib.sha256()
    size = 0
    try:
        with open_upstream(url) as response, path.open("xb") as stream:
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > metadata["size"]:
                    raise OpsError("Tela archive exceeded its published size.")
                checksum.update(block)
                stream.write(block)
    except HTTPError as exc:
        raise OpsError(f"Official Tela CLI archive could not be downloaded (HTTP {exc.code}).") from None
    except (OSError, HTTPException):
        raise OpsError("Network download or temporary storage failed for the Tela CLI archive.") from None
    if size != metadata["size"] or (metadata["sha256"] and checksum.hexdigest() != metadata["sha256"]):
        raise OpsError("Official Tela CLI archive did not match the published size or SHA-256.")
    if metadata["sha256"]:
        print("PASS Official Tela archive SHA-256 verified.")
    else:
        print("WARN This Tela release has no published SHA-256 for the selected archive.")


if __name__ == "__main__":
    try:
        download_selected(sys.argv[1:], Path(os.environ["DRAMAFORGE_TELA_STAGE"]))
    except (KeyError, OSError, OpsError, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        raise SystemExit(1) from None
