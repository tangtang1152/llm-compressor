"""Resumable Block Forward orchestration with explicit physical-NPU attribution.

The numerical implementation remains in block_forward.py / block_mapping.py.
This module changes orchestration and result metadata only.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import block_forward as base
from . import block_forward_core as core


def annotate_cache_parity(result: dict) -> dict:
    """Represent an unexecuted comparison as unknown, never as a failed comparison."""
    passed = result.get("cache_parity") is True
    result["cache_parity"] = True if passed else None
    result["cache_parity_status"] = "passed" if passed else "not_run"
    return result


def normalize_cache_parity_packet(packet: dict) -> bool:
    """Upgrade legacy checkpoint metadata without changing any numerical result."""
    result = packet.get("result")
    if not isinstance(result, dict):
        raise ValueError("Checkpoint does not contain a result object")
    if packet.get("digest") != base.object_hash(result):
        raise ValueError("Checkpoint result digest mismatch; refusing metadata migration")
    if result.get("cache_parity_status") in ("passed", "not_run"):
        return False

    value = result.get("cache_parity")
    if value is True:
        result["cache_parity_status"] = "passed"
        result["cache_parity"] = True
    elif value is False or value is None:
        result["cache_parity_status"] = "not_run"
        result["cache_parity"] = None
    else:
        raise ValueError(f"Unexpected legacy cache_parity value: {value!r}")

    packet["digest"] = base.object_hash(result)
    return True


def validate_cards(cards) -> tuple[str, ...]:
    raw_cards = tuple(str(card).strip() for card in cards or ())
    if not raw_cards:
        raise ValueError("At least one physical NPU must be specified")
    if any(not card.isdecimal() for card in raw_cards):
        raise ValueError("Physical NPU IDs must be decimal integers")
    cards = tuple(str(int(card)) for card in raw_cards)
    if len(cards) != len(set(cards)):
        raise ValueError("Physical NPU IDs must be unique")
    return cards


def assign_tasks(pending, cards):
    """Round-robin mapping assignment; every pending mapping appears exactly once."""
    cards = validate_cards(cards)
    pending = list(pending)
    return {card: pending[index::len(cards)] for index, card in enumerate(cards)}


def prepare(args):
    # Keep the original prepare path and all frozen numerical/source fingerprints intact.
    base.prepare(args)


def gate(root):
    # Keep the original memory gate, replay, and independent Cache Parity preflight intact.
    base.gate(root)


def worker(root, phase, names, interrupt=False):
    if phase not in ("smoke", "formal"):
        raise ValueError(f"Unsupported worker phase: {phase}")
    names = list(names or ())
    if not names or len(names) != len(set(names)):
        raise ValueError("Worker requires a non-empty list of unique mappings")

    dev = base.device()
    physical_npu = validate_cards([os.environ["ASCEND_RT_VISIBLE_DEVICES"]])[0]
    _, cache, search = base.inputs(root)
    manifest = base.read(root / "run_manifest.json")
    if base.torch.npu.get_device_name() != manifest["device_model"]:
        raise ValueError("Device model mismatch")

    samples = cache["samples"]["validation"]
    if phase == "smoke":
        samples = [min(samples, key=lambda sample: sample["length"])]
    identity = base.object_hash(dict(manifest=manifest, phase=phase))
    folder = root / phase
    worker_info = {
        "phase": phase,
        "physical_npu": physical_npu,
        "pid": os.getpid(),
        "assigned_mappings": names,
    }
    worker_digest = base.object_hash(worker_info)

    for name in names:
        out = folder / (name + ".json")
        try:
            if out.exists():
                base.checkpoint(out, identity, name, [sample["sample_id"] for sample in samples])
                continue

            result = base.mapping_result(cache, search, name, samples, manifest["cap"], dev)
            annotate_cache_parity(result)
            packet = dict(
                identity=identity,
                result=result,
                digest=base.object_hash(result),
                worker=worker_info,
                worker_digest=worker_digest,
            )
            base.publish(out, packet)
            base.torch.npu.empty_cache()

            # Simulate a worker interruption only after one durable mapping checkpoint.
            if interrupt:
                return 75
        except Exception:
            base.publish(
                folder / f"error-{os.getpid()}.json",
                dict(
                    mapping=name,
                    device=physical_npu,
                    traceback=traceback.format_exc(),
                    log=str(root / f"{phase}-{os.getpid()}.log"),
                ),
            )
            raise
    return 0


def _mapping_assignment(folder, phase, name):
    packet = base.read(folder / (name + ".json"))
    worker_info = packet.get("worker")
    if worker_info is None:
        return {
            "phase": phase,
            "mapping": name,
            "recorded": False,
            "physical_npu": None,
            "pid": None,
            "assigned_mappings": None,
            "source": "legacy_checkpoint_without_worker_metadata",
        }
    if not isinstance(worker_info, dict) or packet.get("worker_digest") != base.object_hash(worker_info):
        raise ValueError(f"{name}: invalid worker metadata digest")
    if worker_info.get("phase") != phase or name not in worker_info.get("assigned_mappings", []):
        raise ValueError(f"{name}: inconsistent worker attribution")
    physical_npu = validate_cards([worker_info.get("physical_npu")])[0]
    pid = worker_info.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        raise ValueError(f"{name}: invalid worker PID")
    return {
        "phase": phase,
        "mapping": name,
        "recorded": True,
        "physical_npu": physical_npu,
        "pid": pid,
        "assigned_mappings": worker_info["assigned_mappings"],
    }


def _verify_frozen_inputs(root, data, manifest):
    if (
        base.file_sha256(root / "inputs.json") != manifest["inputs_sha256"]
        or data["sources"] != base.sources()
        or data["numerics"] != base.provenance()
        or base.version("transformers") != data["transformers"]
        or base.version("torch-npu") != data["torch_npu"]
        or base.file_sha256(root / "sequence_cap_manifest.json") != manifest["view_sha256"]
        or any(
            base.file_sha256(root / "preflight" / name) != digest
            for name, digest in manifest["gates"].items()
        )
    ):
        raise ValueError("Frozen run provenance mismatch")

    for path, digest in data["hashes"].items():
        if base.file_sha256(path) != digest:
            raise ValueError(f"Changed source {path}")


def _write_execution(root, execution):
    base.publish(root / "execution_manifest.json", execution, replace=True)


def coordinate(root, cards, resume=False):
    cards = validate_cards(cards)
    data = base.read(root / "inputs.json")
    manifest = base.read(root / "run_manifest.json")
    _verify_frozen_inputs(root, data, manifest)

    names = core.expected_mapping_names()
    view = base.read(root / "sequence_cap_manifest.json")
    samples = view["samples"]
    execution = {
        "schema": 1,
        "status": "running",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "run_manifest_sha256": base.file_sha256(root / "run_manifest.json"),
        "inputs_sha256": manifest["inputs_sha256"],
        "runtime_source_sha256": base.file_sha256(Path(__file__)),
        "requested_physical_npus": list(cards),
        "actual_physical_npus": [],
        "worker_processes": [],
        "phases": [],
        "mapping_assignments": [],
    }

    with base.lock(root / ".coordinator.lock"):
        try:
            formal_results = None
            for phase in ("smoke", "formal"):
                folder = root / phase
                if folder.exists() and not resume:
                    raise ValueError(f"Existing {phase} output requires --resume")
                folder.mkdir(exist_ok=True)

                mappings = names if phase == "formal" else names[:4]
                sample_ids = [sample["sample_id"] for sample in samples]
                if phase == "smoke":
                    shortest = min(samples, key=lambda sample: sample["original_length"])
                    sample_ids = [shortest["sample_id"]]

                identity = base.object_hash(dict(manifest=manifest, phase=phase))
                existing_before = [name for name in mappings if (folder / (name + ".json")).exists()]
                skipped = {}
                phase_info = {
                    "phase": phase,
                    "mappings": list(mappings),
                    "resumed_before_run": existing_before,
                    "worker_processes": [],
                    "completed_mappings": [],
                }
                execution["phases"].append(phase_info)
                _write_execution(root, execution)

                for attempt in range(2 if phase == "smoke" else 1):
                    pending = []
                    for name in mappings:
                        path = folder / (name + ".json")
                        if path.exists():
                            base.checkpoint(path, identity, name, sample_ids)
                            digest = base.file_sha256(path)
                            if name in skipped and skipped[name] != digest:
                                raise ValueError(f"Checkpoint replaced during recovery: {name}")
                            skipped[name] = digest
                        else:
                            pending.append(name)

                    assignments = assign_tasks(pending, cards)
                    active = [
                        (index, card, assigned)
                        for index, card in enumerate(cards)
                        if (assigned := assignments[card])
                    ]
                    stop_index = active[-1][0] if phase == "smoke" and attempt == 0 and active else None
                    children = []

                    if active:
                        smi = subprocess.check_output(["/usr/local/bin/npu-smi", "info"], text=True)
                        busy = [
                            card for _, card, _ in active
                            if f"No running processes found in NPU {card} " not in smi
                        ]
                        if busy:
                            raise RuntimeError(f"Requested physical devices are occupied: {busy}")

                    for index, card, assigned in active:
                        stop = index == stop_index
                        log_path = root / f"{phase}-npu{card}-{time.time_ns()}.log"
                        command = [
                            sys.executable,
                            "-u",
                            "-m",
                            __package__ + ".block_forward_runtime",
                            "worker",
                            "--output",
                            str(root),
                            "--phase",
                            phase,
                            "--names",
                            *assigned,
                        ]
                        if stop:
                            command.append("--interrupt")

                        with log_path.open("x") as log:
                            process = subprocess.Popen(
                                command,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                env=dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=card),
                            )
                        children.append({
                            "process": process,
                            "expected_exit_code": 75 if stop else 0,
                            "physical_npu": card,
                            "assigned_mappings": assigned,
                            "log": str(log_path.relative_to(root)),
                        })

                    failures = []
                    for child in children:
                        process = child["process"]
                        exit_code = process.wait()
                        record = {
                            "phase": phase,
                            "physical_npu": child["physical_npu"],
                            "pid": process.pid,
                            "assigned_mappings": child["assigned_mappings"],
                            "expected_exit_code": child["expected_exit_code"],
                            "exit_code": exit_code,
                            "log": child["log"],
                        }
                        phase_info["worker_processes"].append(record)
                        execution["worker_processes"].append(record)
                        _write_execution(root, execution)
                        if exit_code != child["expected_exit_code"]:
                            failures.append((process.pid, exit_code, child["log"]))

                    if failures:
                        raise RuntimeError(f"Block Forward worker failure: {failures}")

                completed = [
                    base.checkpoint(folder / (name + ".json"), identity, name, sample_ids)
                    for name in mappings
                ]
                assignments_for_phase = [
                    _mapping_assignment(folder, phase, name) for name in mappings
                ]
                phase_info["completed_mappings"] = list(mappings)
                phase_info["mapping_assignments"] = assignments_for_phase
                execution["mapping_assignments"].extend(assignments_for_phase)
                used = {
                    item["physical_npu"]
                    for item in execution["worker_processes"]
                }
                execution["actual_physical_npus"] = sorted(used, key=int)
                _write_execution(root, execution)

                if phase == "formal":
                    formal_results = completed

            if formal_results is None:
                raise RuntimeError("Formal phase did not produce results")

            rows = [
                dict(label=manifest["label"], mapping=result["mapping"], **summary)
                for result in formal_results
                for summary in result["summary"]
            ]
            base.publish(root / "summary.json", rows, replace=(root / "summary.json").exists())

            pending_csv = root / "summary.csv.pending"
            with pending_csv.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            pending_csv.replace(root / "summary.csv")

            _verify_frozen_inputs(root, data, manifest)
            execution["status"] = "completed"
            execution["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            _write_execution(root, execution)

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
            subprocess.run(
                ["sha256sum", "--quiet", "-c", "SHA256SUMS"],
                cwd=root,
                check=True,
            )
            print(f"Complete: {len(names)} mappings, {len(rows)} summary rows", flush=True)
        except Exception as exc:
            execution["status"] = "failed"
            execution["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            execution["error"] = {"type": type(exc).__name__, "message": str(exc)}
            _write_execution(root, execution)
            raise


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("prepare", "gate", "run", "worker"))
    parser.add_argument("--output", required=True, type=Path)
    for key in ("validation", "calibration", "search", "dataset"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--cards", nargs="+")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--phase", choices=("smoke", "formal"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--interrupt", action="store_true")
    args = parser.parse_args()

    if args.stage == "prepare":
        prepare(args)
    elif args.stage == "gate":
        gate(args.output)
    elif args.stage == "run":
        if not args.cards:
            parser.error("run requires --cards with one or more physical NPU IDs")
        coordinate(args.output, args.cards, args.resume)
    else:
        if not args.phase or not args.names:
            parser.error("worker requires --phase and --names")
        return worker(args.output, args.phase, args.names, args.interrupt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
