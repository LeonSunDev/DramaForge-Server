"""Private process-group anchor. Signals target the anchor's own live group."""

import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path


def group_empty_except_anchor() -> bool | None:
    # ps briefly shares the group. Ignore that exact child and terminated zombies.
    pgid = os.getpgrp()
    with subprocess.Popen(
        ["/bin/ps", "-axo", "pid=,pgid=,stat="],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    ) as ps:
        try:
            output, _ = ps.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            ps.kill()
            ps.communicate()
            return None
        if ps.returncode:
            return None
        return not any(
            int(pid) not in {os.getpid(), ps.pid} and int(group) == pgid and not state.startswith("Z")
            for pid, group, state in (line.split() for line in output.splitlines())
        )


def publish(path: Path, status: dict) -> None:
    draft = path.with_suffix(".part")
    draft.write_text(json.dumps(status), encoding="utf-8")
    draft.replace(path)


def main() -> int:
    state = Path(sys.argv[1])
    grace = float(sys.argv[2])
    argv = sys.argv[3:]
    if os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0):
        return 125

    def ignore_term(_sig, _frame) -> None:
        # A caught disposition is reset on exec in the CLI child.
        return None

    signal.signal(signal.SIGTERM, ignore_term)
    try:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
    except (OSError, ValueError):
        publish(state, {"start_failed": True, "confirmed": True})
        return 126
    try:
        return supervise(child, state, grace)
    except (OSError, ValueError, TypeError):
        # Loss of the diagnostic channel must not leave the CLI unattended.
        # The parent conservatively quarantines because no valid result exists.
        os.killpg(os.getpgrp(), signal.SIGTERM)
        time.sleep(grace)
        os.killpg(os.getpgrp(), signal.SIGKILL)
        return 125


def supervise(child: subprocess.Popen, state: Path, grace: float) -> int:
    status = {"pid": child.pid, "started_at": time.time(), "exit_code": None, "confirmed": False}
    publish(state, status)
    deadline: float | None = None
    watch_input = True
    while True:
        code = child.poll()
        if code is not None:
            status["exit_code"] = code
            try:
                empty = group_empty_except_anchor()
            except (OSError, ValueError, subprocess.TimeoutExpired):
                empty = None
            if empty is True or (empty is None and deadline is None):
                status["confirmed"] = empty is True
                status["scan_unavailable"] = empty is None
                publish(state, status)
                return 0
            # The CLI returned but left workers behind. Stop only our group.
            if empty is False and deadline is None:
                status["residual_workers"] = True
                os.killpg(os.getpgrp(), signal.SIGTERM)
                deadline = time.monotonic() + grace
        if deadline is not None and time.monotonic() >= deadline:
            status["forced"] = True
            publish(state, status)
            os.killpg(os.getpgrp(), signal.SIGKILL)
        ready, _, _ = select.select([0] if watch_input else [], [], [], 0.03)
        if ready:
            request = os.read(0, 32)
            watch_input = bool(request)
            if deadline is None:
                os.killpg(os.getpgrp(), signal.SIGTERM)
                deadline = time.monotonic() + grace


if __name__ == "__main__":
    raise SystemExit(main())
