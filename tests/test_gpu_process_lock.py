import asyncio
import sys
from pathlib import Path

import pytest

CHILD = """\
import sys
from pathlib import Path
from app.gpu.lock import GpuFileLock
lock = GpuFileLock(Path(sys.argv[1]), sys.argv[2])
if not lock.acquire():
    print("busy", flush=True)
else:
    print("held", flush=True)
    sys.stdin.buffer.read(1)
    lock.close()
"""


async def child(directory: Path, gpu: str) -> tuple[asyncio.subprocess.Process, bytes]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", CHILD, str(directory), gpu,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None
    return proc, await asyncio.wait_for(proc.stdout.readline(), timeout=4)


@pytest.mark.asyncio
@pytest.mark.parametrize("abnormal", [False, True])
async def test_real_processes_contend_and_os_releases_lock(tmp_path: Path, abnormal: bool) -> None:
    owner, status = await child(tmp_path, "GPU-a")
    assert status == b"held\n"
    try:
        contender, status = await child(tmp_path, "GPU-a")
        assert status == b"busy\n"
        assert await asyncio.wait_for(contender.wait(), timeout=4) == 0
        independent, status = await child(tmp_path, "GPU-b")
        assert status == b"held\n"
        await asyncio.wait_for(independent.communicate(b"x"), timeout=4)
        if abnormal:
            owner.kill()
        await asyncio.wait_for(owner.communicate(None if abnormal else b"x"), timeout=4)
        newcomer, status = await child(tmp_path, "GPU-a")
        assert status == b"held\n"
        await asyncio.wait_for(newcomer.communicate(b"x"), timeout=4)
        assert len(list(tmp_path.glob("*.lock"))) == 2
    finally:
        if owner.returncode is None:
            owner.kill()
            await owner.wait()
