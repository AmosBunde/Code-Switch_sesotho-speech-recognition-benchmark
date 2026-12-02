"""Command line: ``csasr run`` to transcribe, ``csasr report`` to score."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from .models import SYSTEMS

DEFAULT_DATA = "data/dataset_v2"
DEFAULT_OUT = "results"


def main() -> None:
    parser = argparse.ArgumentParser(prog="csasr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="transcribe every clip with one or all systems")
    run.add_argument("--system", default="all", choices=["all", *SYSTEMS])
    run.add_argument("--data", default=DEFAULT_DATA)
    run.add_argument("--out", default=DEFAULT_OUT)
    run.add_argument("--passes", type=int, default=1, help="timing passes over the clips")

    report = sub.add_parser("report", help="score saved transcripts and write results/metrics.json")
    report.add_argument("--data", default=DEFAULT_DATA)
    report.add_argument("--out", default=DEFAULT_OUT)

    args = parser.parse_args()
    if args.command == "run":
        if args.system == "all":
            # One process per system keeps memory and timing figures separate.
            for name in SYSTEMS:
                print(f"== {name}", flush=True)
                subprocess.run(
                    [sys.executable, "-m", "csasr.cli", "run", "--system", name,
                     "--data", args.data, "--out", args.out, "--passes", str(args.passes)],
                    check=True,
                )
        else:
            from .run import run_system

            print(json.dumps(run_system(args.system, args.data, args.out, args.passes), indent=2))
    else:
        from .report import write_report

        write_report(args.data, args.out)


if __name__ == "__main__":
    main()
