from typing import Final

JOB_STATES: Final[frozenset[str]] = frozenset(
    {
        "queued",
        "preparing",
        "waiting_gpu",
        "running",
        "postprocessing",
        "completed",
        "failed",
        "canceling",
        "canceled",
        "interrupted",
    }
)

TRANSITIONS: Final[dict[str, frozenset[str]]] = {
    "queued": frozenset({"preparing", "canceled"}),
    "preparing": frozenset({"waiting_gpu", "running", "failed", "canceling", "interrupted"}),
    "waiting_gpu": frozenset({"running", "failed", "canceling", "interrupted"}),
    "running": frozenset({"postprocessing", "failed", "canceling", "interrupted"}),
    "postprocessing": frozenset({"completed", "failed", "canceling", "interrupted"}),
    "canceling": frozenset({"canceled", "interrupted"}),
    "failed": frozenset({"queued"}),
    "canceled": frozenset({"queued"}),
    "interrupted": frozenset({"queued"}),
    "completed": frozenset(),
}


def can_transition(current: str, target: str) -> bool:
    return target in TRANSITIONS.get(current, frozenset())
