#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python="${DF_INSTALL_PYTHON:-python3}"
if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
fi
if ! command -v "$python" >/dev/null 2>&1; then
    printf '%s\n' 'Install Python 3 or set DF_INSTALL_PYTHON to its executable.' >&2
    exit 1
fi

exec "$python" - "$@" <<'PY'
from __future__ import annotations

import os
import re
import shutil
import stat
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path


config = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models.yaml")
if len(sys.argv) > 2:
    raise SystemExit("Usage: bash scripts/fix-h3-image-paths.sh [models.yaml]")
if not config.is_file() or config.is_symlink():
    raise SystemExit(f"Expected a regular model config file: {config}")

text = config.read_text(encoding="utf-8")
entries = list(re.finditer(r"(?m)^  - id: ([^\n]+)\s*$", text))
matches = [index for index, match in enumerate(entries) if match.group(1).strip() == "h3-image-int8"]
if len(matches) != 1:
    raise SystemExit("Expected exactly one h3-image-int8 profile in the model config.")
index = matches[0]
start = entries[index].start()
end = entries[index + 1].start() if index + 1 < len(entries) else len(text)
block = text[start:end]

values = (
    (
        "    ",
        "checkpoint",
        "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
    ),
    (
        "    ",
        "text_encoder",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    ),
    (
        "      ",
        "image_vae_path",
        "vae/minimax_h3_image_vae_fp16.safetensors",
    ),
)
for indent, key, value in values:
    pattern = re.compile(rf"(?m)^{re.escape(indent + key)}:.*$")
    block, count = pattern.subn(f"{indent}{key}: {value}", block)
    if count != 1:
        raise SystemExit(f"Expected exactly one {key} field in h3-image-int8; found {count}.")

updated = text[:start] + block + text[end:]
if updated == text:
    print(f"H3 Image paths already match the model root in {config}.")
    raise SystemExit(0)

stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
backup = config.with_name(f"{config.name}.bak-{stamp}")
shutil.copy2(config, backup)
mode = stat.S_IMODE(config.stat().st_mode)
fd, temporary = tempfile.mkstemp(prefix=f".{config.name}.", suffix=".tmp", dir=config.parent)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(updated)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temporary, mode)
    os.replace(temporary, config)
except BaseException:
    try:
        os.unlink(temporary)
    except FileNotFoundError:
        pass
    raise

print(f"Updated H3 Image weight paths in {config}.")
print(f"Original config backed up to {backup}.")
print("The enabled flag and verification record were preserved; changed profiles require fresh acceptance.")
PY
