import argparse
import asyncio
import json
from pathlib import Path

from app.config.settings import settings
from app.gpu.monitor import NvmlMonitor
from app.ops.tela_diagnostics import diagnostic_report, hide_api_key, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Tela CLI and NVIDIA diagnosis.")
    parser.add_argument("--output", type=Path, help="Save a new sanitized JSON report")
    args = parser.parse_args()
    report = asyncio.run(diagnostic_report(settings, NvmlMonitor(settings.gpu.monitor_interval_seconds)))
    if args.output is not None:
        try:
            write_report(args.output, report, api_key=settings.api_key)
        except OSError:
            parser.exit(1, "Cannot create the report file; choose a new writable path.\n")
    else:
        print(json.dumps(hide_api_key(report, settings.api_key), ensure_ascii=False, default=str, indent=2))


if __name__ == "__main__":
    main()
