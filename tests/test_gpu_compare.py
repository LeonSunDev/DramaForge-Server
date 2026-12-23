import pytest

from app.ops.gpu_compare import compare_reports


def report(name: str, *, budget: str = "10gib", seconds: float = 12.0) -> dict:
    return {
        "kind": "linux_tela_acceptance", "passed": True,
        "gpu_device": {"name": name},
        "runs": [{
            "passed": True, "status": "completed", "model_id": "h3-image-int8", "mode": "text_to_image",
            "parameter_case": {"width": 512}, "fingerprints": {"checkpoint_sha256": "a" * 64},
            "quantization": {"dit": "int8", "text": "int8"}, "vram_budget": budget,
            "performance": {"cli_supervised_seconds": seconds, "gpu_used_bytes_sampled_peak": 9_000_000_000,
                             "estimated_gpu_cost": None, "cost_currency": None},
        }],
    }


def test_compare_reports_uses_only_matching_measured_runs() -> None:
    comparison = compare_reports(report("NVIDIA GeForce RTX 3080 Ti"), report("NVIDIA GeForce RTX 4090", seconds=6))
    assert comparison["comparison_count"] == 1
    row = comparison["comparisons"][0]
    assert row["rtx_3080_ti"]["cli_seconds"] == 12
    assert row["rtx_4090"]["cli_seconds"] == 6
    assert row["rtx_3080_ti"]["estimated_cost"] is None


def test_compare_rejects_budget_mismatch() -> None:
    with pytest.raises(ValueError, match="no matching"):
        compare_reports(report("RTX 3080 Ti", budget="10gib"), report("RTX 4090", budget="20gib"))
