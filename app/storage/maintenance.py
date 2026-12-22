import fcntl
from pathlib import Path
from typing import TextIO


class StorageLock:
    def __init__(self, root: Path, *, blocking: bool = False) -> None:
        self.path = root / '.dramaforge-storage.lock'
        self.blocking = blocking
        self._file: TextIO | None = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = self.path.open('a+')
        flags = fcntl.LOCK_EX | (0 if self.blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(lock_file.fileno(), flags)
            self._file = lock_file
            return True
        except BlockingIOError:
            lock_file.close()
            return False
        except OSError:
            lock_file.close()
            raise

    def release(self) -> None:
        lock_file = self._file
        if lock_file is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()
            self._file = None
