"""Safely normalize legacy Block Forward cache-parity metadata without rerunning.

Dry-run by default. Pass --apply to atomically rewrite only checkpoint metadata.
Numerical summaries/tensors are untouched; each checkpoint digest is refreshed.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from . import block_forward as base
from .block_forward_runtime import normalize_cache_parity_packet


def migrate(root: Path, phases, apply: bool = False):
    changed = []
    for phase in phases:
        folder = root / phase
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            packet = base.read(path)
            if "result" not in packet:
                continue
            if not normalize_cache_parity_packet(packet):
                continue
            changed.append(path)
            print(f"{'UPDATE' if apply else 'WOULD UPDATE'} {path}")
            if apply:
                backup = path.with_name(path.name + ".bak." + time.strftime("%Y%m%d_%H%M%S"))
                shutil.copy2(path, backup)
                base.publish(path, packet, replace=True)

    if apply and changed:
        files = sorted(
            path for path in root.rglob("*")
            if path.is_file() and path.suffix in (".json", ".csv")
        )
        (root / "SHA256SUMS").write_text(
            "".join(
                f"{base.file_sha256(path)}  {path.relative_to(root)}\n"
                for path in files
            )
        )
    print(f"{'Updated' if apply else 'Would update'} {len(changed)} checkpoint(s)")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", choices=("smoke", "formal", "both"), default="both")
    parser.add_argument("--apply", action="store_true", help="Write changes; otherwise perform a dry run")
    args = parser.parse_args()
    phases = ("smoke", "formal") if args.phase == "both" else (args.phase,)
    migrate(args.output, phases, apply=args.apply)


if __name__ == "__main__":
    main()
