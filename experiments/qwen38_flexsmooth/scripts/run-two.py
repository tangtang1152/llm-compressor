"""Compatibility launcher for the shared Block Forward NPU scheduler.

Defaults to physical NPUs 4 and 5, matching the historical two-card run.
Pass --cards 4 5 6 7 to use four cards, or any other distinct physical IDs.
No external resume-smoke.txt file is required.
"""
import argparse
from pathlib import Path

from experiments.qwen38_flexsmooth.block_forward_runtime import coordinate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Prepared Block Forward run directory")
    parser.add_argument("--cards", nargs="+", default=["4", "5"])
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Refuse existing smoke/formal checkpoints instead of validating and resuming them",
    )
    args = parser.parse_args()
    coordinate(args.output, args.cards, resume=not args.no_resume)


if __name__ == "__main__":
    main()
