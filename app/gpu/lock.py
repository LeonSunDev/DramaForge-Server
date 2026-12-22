import asyncio
import fcntl
import hashlib
import os
import stat
from pathlib import Path


class GpuFileLock:
    """A nonblocking flock on a persistent file in the shared local directory."""

    def __init__(self, directory: Path, gpu_uuid: str) -> None:
        key = hashlib.sha256(gpu_uuid.encode()).hexdigest()
        self.path = directory / f"gpu-{key}.lock"
        self._fd: int | None = None

    def acquire(self) -> bool:
        if self._fd is not None:
            raise RuntimeError("GPU lock is already held by this handle")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.path.parent.is_symlink():
            raise OSError("GPU lock directory must not be a symlink")
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise OSError("GPU lock must be a regular file with one link")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return True

    async def try_acquire(self) -> bool:
        task = asyncio.create_task(asyncio.to_thread(self.acquire))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            def close_if_acquired(result: asyncio.Task[bool]) -> None:
                if not result.cancelled() and result.exception() is None and result.result():
                    self.close()

            task.add_done_callback(close_if_acquired)
            raise

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)
