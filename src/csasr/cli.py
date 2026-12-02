"""Command line: ``csasr run`` to transcribe, ``csasr report`` to score.

``csasr quantize`` converts one system to 8-bit and saves it; ``csasr run``
calls it when needed, in a process of its own.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from .models import SYSTEMS

DEFAULT_DATA = "data/dataset_v2"
DEFAULT_OUT = "results"
TIMING_PASSES = 3  # the same default as csasr.run, which is too heavy to import here


def main() -> None:
    parser = argparse.ArgumentParser(prog="csasr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="transcribe every clip with one or all systems")
    run.add_argument("--system", default="all", choices=["all", *SYSTEMS])
    run.add_argument("--data", default=DEFAULT_DATA)
    run.add_argument("--out", default=DEFAULT_OUT)
    run.add_argument("--passes", type=int, default=TIMING_PASSES, help="timing passes over the clips")

    quantize = sub.add_parser("quantize", help="convert one 8-bit system and save it to the cache")
    quantize.add_argument("--system", required=True, choices=[n for n, s in SYSTEMS.items() if s.int8])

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
            from .models import int8_path
            from .run import run_system

            if SYSTEMS[args.system].int8 and not int8_path(SYSTEMS[args.system]).exists():
                # Converted in a separate process, so that this one never
                # holds the full-precision model.
                subprocess.run([sys.executable, "-m", "csasr.cli", "quantize", "--system", args.system], check=True)
            print(json.dumps(run_system(args.system, args.data, args.out, args.passes), indent=2))
    elif args.command == "quantize":
        from .models import prepare_int8

        print(f"saved {prepare_int8(SYSTEMS[args.system])}")
    else:
        from .report import write_report

        write_report(args.data, args.out)


if __name__ == "__main__":
    main()
