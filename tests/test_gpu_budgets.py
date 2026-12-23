from app.gpu.budgets import parse_vram_budget_mb, suggest_vram_budget
from app.gpu.manager import MIB


def test_standard_vram_budget_presets() -> None:
    expected = {8: 6, 12: 10, 16: 14, 24: 20}
    for capacity, budget in expected.items():
        suggested = suggest_vram_budget(capacity * 1024 * MIB, capacity * 1024 * MIB)
        assert suggested.tier_gib == capacity
        assert suggested.budget_mb == budget * 1024
        assert suggested.basis == "capacity_preset"


def test_nonstandard_budget_uses_free_memory_and_reserve() -> None:
    suggestion = suggest_vram_budget(10 * 1024 * MIB, 8 * 1024 * MIB, minimum_reserve_mb=1024)
    assert suggestion.tier_gib is None
    assert suggestion.reserve_mb == 1024
    assert suggestion.budget_mb == 7 * 1024
    assert suggestion.basis == "free_memory_after_reserve"
    assert suggest_vram_budget(10 * 1024 * MIB, None).budget_mb is None


def test_budget_parser_distinguishes_decimal_and_binary_units() -> None:
    assert parse_vram_budget_mb("10gib") == 10 * 1024
    assert parse_vram_budget_mb("10000mb") == 9537
    assert parse_vram_budget_mb("auto") is None
