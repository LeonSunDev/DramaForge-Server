from __future__ import annotations

import math
import re
from dataclasses import dataclass

MIB = 1024**2
GIB = 1024**3
VRAM_BUDGET_PRESETS_GIB = {8: 6, 12: 10, 16: 14, 24: 20}


@dataclass(frozen=True)
class VramBudgetSuggestion:
    tier_gib: int | None
    budget_mb: int | None
    reserve_mb: int
    basis: str


def _rounded_gib(total_bytes: int) -> int | None:
    total_gib = total_bytes / GIB
    return next((tier for tier in VRAM_BUDGET_PRESETS_GIB if abs(total_gib - tier) <= 0.2), None)


def suggest_vram_budget(
    total_bytes: int | None, free_bytes: int | None, *, minimum_reserve_mb: int = 1024,
) -> VramBudgetSuggestion:
    """Return a starting budget, with an extra reserve for nonstandard cards."""
    if total_bytes is None or total_bytes <= 0:
        return VramBudgetSuggestion(None, None, minimum_reserve_mb, "capacity_unavailable")
    tier = _rounded_gib(total_bytes)
    if tier is not None:
        return VramBudgetSuggestion(
            tier, VRAM_BUDGET_PRESETS_GIB[tier] * 1024, minimum_reserve_mb, "capacity_preset",
        )
    if free_bytes is None:
        return VramBudgetSuggestion(None, None, minimum_reserve_mb, "free_memory_unavailable")
    reserve_bytes = max(minimum_reserve_mb * MIB, math.ceil(total_bytes * 0.1 / MIB) * MIB)
    usable_bytes = max(0, min(total_bytes, free_bytes) - reserve_bytes)
    # Round down to 256 MiB so the recommendation does not consume the safety margin.
    budget_mb = usable_bytes // (256 * MIB) * 256
    return VramBudgetSuggestion(None, budget_mb or None, reserve_bytes // MIB, "free_memory_after_reserve")


def parse_vram_budget_mb(value: str) -> int | None:
    """Parse Tela budget values to MiB; return None for Tela's automatic mode."""
    if value == "auto":
        return None
    match = re.fullmatch(r"([1-9][0-9]{0,4})(mb|mib|gb|gib)", value)
    if match is None:
        raise ValueError("VRAM budget must be auto or a positive MB/MiB/GB/GiB value")
    amount = int(match.group(1))
    unit = match.group(2)
    if unit in {"mb", "gb"}:
        bytes_value = amount * (1_000_000 if unit == "mb" else 1_000_000_000)
    else:
        bytes_value = amount * (MIB if unit == "mib" else GIB)
    return math.ceil(bytes_value / MIB)


def format_suggestion(suggestion: VramBudgetSuggestion) -> str:
    if suggestion.budget_mb is None:
        return "Unavailable"
    if suggestion.budget_mb % 1024 == 0:
        return f"{suggestion.budget_mb // 1024} GiB"
    return f"{suggestion.budget_mb} MiB"
