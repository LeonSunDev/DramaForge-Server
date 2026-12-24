"""Bounded log handling and best-effort parsing of Tela sampling progress."""

import asyncio
import os
import re
import stat
from collections.abc import Callable, Iterable
from pathlib import Path

MAX_LOG_LINE = 4096
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SAMPLING_COUNT = re.compile(
    r"\b(?:sampling|denoising|steps?)\s*[:=]?\s*(\d{1,5})\s*/\s*(\d{1,5})\b",
    re.IGNORECASE,
)
TQDM_COUNT = re.compile(r"\d{1,3}%\s*\|[^\r\n]*?\|\s*(\d{1,5})\s*/\s*(\d{1,5})\b")
SAMPLING_PERCENT = re.compile(r"\b(?:sampling|denoising)\s*[:=]?\s*(\d{1,3})%", re.IGNORECASE)
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
PATH_OR_URL = re.compile(r"(?:[A-Za-z][A-Za-z0-9+.-]*://|(?<![\w-])/)[^\s\"'<>|]+")
SECRET_LINE = re.compile(
    r"authorization|bearer\s|api[_ -]?key|password|secret|(?:access[_ -]?)?token\s*[:=]",
    re.IGNORECASE,
)


def sampling_progress(line: str, expected_steps: int) -> float | None:
    """Recognize sampling counters matching the requested step count.

    Unlabelled tqdm bars are accepted only when their total matches the
    requested steps. Unknown output stays unknown.
    """
    if not 1 <= expected_steps <= 1000:
        return None
    line = ANSI_ESCAPE.sub("", line)
    match = SAMPLING_COUNT.search(line) or TQDM_COUNT.search(line)
    if match:
        current, total = map(int, match.groups())
        if total == expected_steps and 0 <= current <= total:
            return current / total
        return None
    match = SAMPLING_PERCENT.search(line)
    if match and (percent := int(match.group(1))) <= 100:
        return percent / 100
    return None


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    for secret in sorted({value for value in secrets if value}, key=len, reverse=True):
        text = text.replace(secret, "[redacted]")
    text = CONTROL.sub("", text)
    if SECRET_LINE.search(text):
        return "[sensitive diagnostic omitted]"
    return PATH_OR_URL.sub("[redacted path]", text)


class BoundedLog:
    def __init__(
        self, path: Path, limit: int, secrets: Iterable[str], *, on_line: Callable[[str], None] | None = None,
    ) -> None:
        self.path = path
        self.limit = limit
        self.secrets = tuple(secrets)
        self.head = bytearray()
        self.truncated = False
        self.write_failed = False
        self._lock = asyncio.Lock()
        self.on_line = on_line

    def initialize(self) -> None:
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        os.close(fd)

    def _append(self, content: bytes) -> None:
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(fd, "ab") as stream:
            stream.write(content)

    async def _line(self, channel: str, line: bytes | None) -> None:
        if line is not None and self.on_line is not None:
            self.on_line(line.decode("utf-8", "replace"))
        message = (
            "[oversized diagnostic omitted]" if line is None
            else redact(ANSI_ESCAPE.sub("", line.decode("utf-8", "replace")), self.secrets)
        )
        row = f"[{channel}] {message}\n".encode()
        async with self._lock:
            if len(self.head) + len(row) <= self.limit:
                self.head.extend(row)
                if not self.write_failed:
                    try:
                        await asyncio.to_thread(self._append, row)
                    except OSError:
                        # Keep draining both streams even when the log disk fails.
                        self.write_failed = True
            else:
                self.truncated = True

    async def drain(self, stream: asyncio.StreamReader, channel: str) -> None:
        pending = bytearray()
        oversized = False
        previous_cr = False
        while chunk := await stream.read(8192):
            # CLI progress bars often update in place using carriage returns.
            start = 0
            for separator in re.finditer(rb"[\r\n]", chunk):
                fragment = chunk[start:separator.start()]
                delimiter = separator.group()
                if previous_cr and not fragment and delimiter == b"\n":
                    previous_cr = False
                    start = separator.end()
                    continue
                if not oversized:
                    if len(pending) + len(fragment) > MAX_LOG_LINE:
                        oversized = True
                        pending.clear()
                    else:
                        pending.extend(fragment)
                await self._line(channel, None if oversized else bytes(pending))
                pending.clear()
                oversized = False
                previous_cr = delimiter == b"\r"
                start = separator.end()
            fragment = chunk[start:]
            if fragment:
                previous_cr = False
                if not oversized:
                    if len(pending) + len(fragment) > MAX_LOG_LINE:
                        oversized = True
                        pending.clear()
                    else:
                        pending.extend(fragment)
        if pending or oversized:
            await self._line(channel, None if oversized else bytes(pending))


def read_attempt_log(root: Path, job: str, attempt: str, limit: int) -> dict[str, str | bool] | None:
    if any(part in {"", ".", ".."} or Path(part).name != part for part in (job, attempt)):
        return None
    directories: list[int] = []
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        directories.append(os.open(root.resolve(), directory_flags))
        for part in ("jobs", job, attempt, "logs"):
            directories.append(os.open(part, directory_flags, dir_fd=directories[-1]))
        fd = os.open("tela.log", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directories[-1])
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return None
            content = stream.read(limit + 1)
        return {"text": content[:limit].decode("utf-8", "replace"), "truncated": len(content) > limit}
    except (OSError, RuntimeError):
        return None
    finally:
        for directory in reversed(directories):
            os.close(directory)
