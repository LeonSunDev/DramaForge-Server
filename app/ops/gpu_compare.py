from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read acceptance report: {path.name}") from exc
    if not isinstance(report, dict) or report.get("kind") != "linux_tela_acceptance" or report.get("passed") is not True:
        raise ValueError(f"{path.name} is not a successful real hardware acceptance report")
    return report


def _gpu_label(report: dict[str, Any]) -> str:
    device = report.get("gpu_device")
    name = device.get("name") if isinstance(device, dict) else None
    if not isinstance(name, str):
        raise TypeError("Acceptance report is missing the sampled GPU model name")
    normalized = " ".join(name.casefold().split())
    if "3080 ti" in normalized:
        return "RTX 3080 Ti"
    if "4090" in normalized:
        return "RTX 4090"
    return name


def _key(run: dict[str, Any], cli_version: str | None) -> str:
    fingerprints = run.get("fingerprints", {})
    weight_fingerprints = ({key: value for key, value in fingerprints.items() if key != "cli_sha256"}
                           if isinstance(fingerprints, dict) else fingerprints)
    evidence = run.get("verification_candidate")
    identity = {
        "model_id": run.get("model_id"), "mode": run.get("mode"),
        "parameter_case": run.get("parameter_case"), "weight_fingerprints": weight_fingerprints,
        "profile_sha256": run.get("profile_sha256") or (
            evidence.get("profile_sha256") if isinstance(evidence, dict) else None
        ),
        "cli_version": cli_version, "quantization": run.get("quantization"), "vram_budget": run.get("vram_budget"),
    }
    return json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)


def compare_reports(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    first_gpu, second_gpu = _gpu_label(first), _gpu_label(second)
    labels = {first_gpu, second_gpu}
    if labels != {"RTX 3080 Ti", "RTX 4090"}:
        raise ValueError("Provide one successful RTX 3080 Ti report and one successful RTX 4090 report")
    rows: dict[str, dict[str, dict[str, Any]]] = {first_gpu: {}, second_gpu: {}}
    for label, report in ((first_gpu, first), (second_gpu, second)):
        for run in report.get("runs", []):
            if not isinstance(run, dict) or run.get("passed") is not True or run.get("status") != "completed":
                continue
            performance = run.get("performance")
            if not isinstance(performance, dict):
                continue
            key = _key(run, report.get("tela_version") if isinstance(report.get("tela_version"), str) else None)
            rows[label][key] = {
                "model_id": run.get("model_id"), "mode": run.get("mode"),
                "parameter_case": run.get("parameter_case"), "quantization": run.get("quantization"),
                "vram_budget": run.get("vram_budget"),
                "cli_seconds": performance.get("cli_supervised_seconds"),
                "gpu_peak_bytes": performance.get("gpu_used_bytes_sampled_peak"),
                "estimated_cost": performance.get("estimated_gpu_cost"),
                "currency": performance.get("cost_currency"),
            }
    common = sorted(set(rows[first_gpu]) & set(rows[second_gpu]))
    if not common:
        raise ValueError("Reports have no matching successful task, weights, quantization, and VRAM budget")
    comparisons = []
    for key in common:
        a, b = rows["RTX 3080 Ti"][key], rows["RTX 4090"][key]
        comparisons.append({
            **{name: a[name] for name in ("model_id", "mode", "parameter_case", "quantization", "vram_budget")},
            "rtx_3080_ti": {name: a[name] for name in ("cli_seconds", "gpu_peak_bytes", "estimated_cost", "currency")},
            "rtx_4090": {name: b[name] for name in ("cli_seconds", "gpu_peak_bytes", "estimated_cost", "currency")},
        })
    return {"kind": "measured_gpu_comparison", "comparison_count": len(comparisons), "comparisons": comparisons}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare matching measured Tela acceptance runs from two GPUs.")
    parser.add_argument("first", type=Path, help="Successful RTX 3080 Ti or RTX 4090 acceptance JSON")
    parser.add_argument("second", type=Path, help="Successful report from the other GPU")
    parser.add_argument("--json", action="store_true", help="Print a JSON comparison")
    args = parser.parse_args()
    try:
        comparison = compare_reports(_load(args.first), _load(args.second))
    except (TypeError, ValueError) as exc:
        parser.exit(2, f"FAIL {exc}\n")
    if args.json:
        print(json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False))
        return
    print("Measured Tela GPU comparison (matching successful acceptance runs)")
    for row in comparison["comparisons"]:
        print(f"\n{row['model_id']} / {row['mode']} / {row['vram_budget']} / {row['quantization']}")
        for label, key in (("RTX 3080 Ti", "rtx_3080_ti"), ("RTX 4090", "rtx_4090")):
            values = row[key]
            peak = values["gpu_peak_bytes"]
            peak_text = f"{peak / 1024**3:.2f} GiB" if isinstance(peak, int) else "Not measured"
            duration = values["cli_seconds"]
            duration_text = f"{duration:.2f} s" if isinstance(duration, (int, float)) else "Not measured"
            cost = values["estimated_cost"]
            cost_text = f"{cost} {values['currency']}" if cost is not None and values["currency"] else "Not configured"
            print(f"  {label:12} time {duration_text}; sampled peak {peak_text}; estimated task cost {cost_text}")


if __name__ == "__main__":
    main()
