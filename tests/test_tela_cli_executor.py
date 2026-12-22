import asyncio
import sys
from pathlib import Path

import pytest

from app.engines.tela.command_builder import CliCommand, child_environment
from app.engines.tela.executor import CliExecutor, group_quiescent


def command(tmp_path: Path, source: str, *args: str) -> CliCommand:
    script = tmp_path / "local fixture.py"
    script.write_text(source)
    python = Path(sys.executable)
    return CliCommand((str(python), str(script), *args), tmp_path, child_environment(python))


@pytest.mark.asyncio
async def test_live_stdout_stderr_and_literal_unicode_argument(tmp_path: Path) -> None:
    prompt = '中文 "quoted"\n$(echo literal) ; &'
    cli = command(tmp_path, """
import sys, time
from pathlib import Path
Path("received.txt").write_text(sys.argv[1], encoding="utf-8")
print("stdout ready", flush=True)
print("stderr ready", file=sys.stderr, flush=True)
print("credential-redaction-test", flush=True)
while not Path("resume").exists():
    time.sleep(0.02)
""", prompt)
    handle = CliExecutor(timeout=5, grace=0.15, log_limit=1024).start(
        cli, tmp_path, secrets=("credential-redaction-test",),
    )
    try:
        async with asyncio.timeout(3):
            while True:
                path = tmp_path / "tela.log"
                observed = path.read_text() if path.exists() else ""
                if "[stdout] stdout ready" in observed and "[stderr] stderr ready" in observed:
                    break
                await asyncio.sleep(0.02)
        assert not handle.task.done()
        assert (tmp_path / "received.txt").read_text() == prompt
    finally:
        (tmp_path / "resume").touch()
        result = await handle.wait()
    assert result.exit_code == 0 and result.termination_confirmed
    assert result.process_id and result.process_group_id
    assert "[redacted]" in result.captured_log and "credential-redaction-test" not in result.captured_log


@pytest.mark.asyncio
async def test_large_output_stays_bounded_and_nonzero_exit_is_retained(tmp_path: Path) -> None:
    cli = command(tmp_path, """
import sys
for _ in range(10000):
    print("out " + "a" * 120)
    print("err " + "b" * 120, file=sys.stderr)
sys.stdout.write("z" * 200000)
sys.exit(4)
""")
    result = await CliExecutor(timeout=8, grace=0.15, log_limit=4096).start(cli, tmp_path).wait()
    assert result.exit_code == 4 and result.error_code == "TELA_EXECUTION_FAILED"
    assert result.termination_confirmed and result.log_truncated and not result.timed_out
    assert (tmp_path / "tela.log").stat().st_size <= 4096
    assert len(result.captured_log.encode()) <= 4096


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
async def test_cancel_and_timeout_reap_owned_group_with_term_resistant_child(tmp_path: Path, timeout: bool) -> None:
    cli = command(tmp_path, """
import signal, subprocess, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c",
    "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)"])
Path("descendant").write_text(str(child.pid))
time.sleep(30)
""")
    handle = CliExecutor(timeout=0.8 if timeout else 8, grace=0.15, log_limit=1024).start(cli, tmp_path)
    try:
        async with asyncio.timeout(3):
            while not (tmp_path / "descendant").exists():
                await asyncio.sleep(0.02)
        if not timeout:
            handle.stop()
        result = await handle.wait()
    finally:
        if not handle.task.done():
            handle.stop()
            await handle.wait()
    assert result.termination_confirmed
    assert result.timed_out is timeout and result.cancel_requested is not timeout
    assert result.error_code == ("TELA_EXECUTION_TIMEOUT" if timeout else None)
    assert result.process_group_id is not None and await group_quiescent(result.process_group_id)


@pytest.mark.asyncio
async def test_graceful_cancellation_and_executable_with_spaces(tmp_path: Path) -> None:
    executable = tmp_path / "fake tela cli"
    executable.write_text(f"""#!{sys.executable}
import signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *args: exit(0))
Path("waiting").touch()
while True:
    time.sleep(0.05)
""")
    executable.chmod(0o700)
    env = child_environment(executable)
    handle = CliExecutor(timeout=5, grace=0.5, log_limit=1024).start(
        CliCommand((str(executable),), tmp_path, env), tmp_path,
    )
    async with asyncio.timeout(3):
        while not (tmp_path / "waiting").exists():
            await asyncio.sleep(0.02)
    handle.stop()
    result = await handle.wait()
    assert result.cancel_requested and result.termination_confirmed
    assert result.exit_code == 0


@pytest.mark.asyncio
async def test_missing_program_reports_start_failure_without_a_live_group(tmp_path: Path) -> None:
    executable = tmp_path / "missing"
    result = await CliExecutor(timeout=3, grace=0.15, log_limit=1024).start(
        CliCommand((str(executable),), tmp_path, child_environment(executable)), tmp_path,
    ).wait()
    assert result.error_code == "TELA_PROCESS_START_FAILED"
    assert result.termination_confirmed and result.process_id is None
