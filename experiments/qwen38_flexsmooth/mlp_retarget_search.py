"""Rebind an existing C/D Search result to a new Capture's Validation view.

This is only valid when both captures use the exact same BF16 model checkpoint,
layer geometry and Search implementation. It does not alter any selected scales.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .mlp_search import _load_capture, _search_source_hashes
from .mlp_storage import atomic_torch_save, file_sha256


def retarget_search(
    old_capture_dir: Path,
    new_capture_dir: Path,
    search_path: Path,
    output_path: Path,
) -> dict:
    old_capture, old_capture_sha = _load_capture(Path(old_capture_dir))
    new_capture, new_capture_sha = _load_capture(Path(new_capture_dir))
    search_path, output_path = Path(search_path), Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite retargeted Search output: {output_path}")
    if not isinstance(new_capture.get("validation_selection"), dict):
        raise ValueError("Target Capture has no task-balanced Validation selection manifest")
    search = torch.load(search_path, map_location="cpu", weights_only=True)

    if search.get("schema") != 1 or search.get("kind") != "qwen38-mlp-cd-search-results" or not search.get("complete"):
        raise ValueError("Expected a complete aggregated Qwen3.8 MLP C/D Search result")
    if search.get("capture_sha256") != old_capture_sha:
        raise ValueError("Source Search result does not belong to the supplied original Capture")
    if search.get("sources") != _search_source_hashes():
        raise ValueError("Search source fingerprint differs; do not retarget across Search implementations")

    for field in ("model_sha256", "model_files"):
        if old_capture.get(field) != new_capture.get(field) or search.get(field) != new_capture.get(field):
            raise ValueError(f"Cannot retarget Search: {field} differs between captures")
    if old_capture.get("layers") != new_capture.get("layers"):
        raise ValueError("Cannot retarget Search: C/D layer geometry differs")
    old_layers = sorted(int(key) for key in old_capture["layer_records"])
    new_layers = sorted(int(key) for key in new_capture["layer_records"])
    if old_layers != new_layers:
        raise ValueError("Cannot retarget Search: captured layer sets differ")

    groups = search.get("groups", {})
    for layer in new_layers:
        for mapping_type, width_key in (("C", "hidden_size"), ("D", "intermediate_size")):
            key = f"{mapping_type}/layer-{layer:02d}"
            group = groups.get(key)
            if group is None:
                raise ValueError(f"Search result is missing {key}")
            mapping = new_capture["layer_records"][str(layer)]["mapping"]
            expected_width = int(mapping[width_key])
            for objective in ("W-only", "W+A"):
                run = group.get("runs", {}).get(objective)
                scale = run.get("scale") if isinstance(run, dict) else None
                if not isinstance(scale, torch.Tensor) or tuple(scale.shape) != (expected_width,):
                    raise ValueError(f"Invalid scale geometry for {key}/{objective}")
                if not torch.isfinite(scale).all() or not (scale > 0).all():
                    raise ValueError(f"Invalid scale values for {key}/{objective}")

    retargeted = dict(search)
    retargeted["capture_sha256"] = new_capture_sha
    retargeted["capture_manifest_sha256"] = new_capture.get("manifest_sha256")
    retargeted["retargeted_from_capture_sha256"] = old_capture_sha
    retargeted["retargeted_from_search_sha256"] = file_sha256(search_path)
    retargeted["retarget_reason"] = (
        "Reuse frozen C/D scales from the original global-token Search; evaluate them "
        "on the new task-balanced Validation sample from the same BF16 model checkpoint."
    )
    retargeted["validation_selection_sha256"] = new_capture.get("validation_selection", {}).get("ids_sha256")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(output_path, retargeted)
    return {
        "output": str(output_path),
        "source_capture_sha256": old_capture_sha,
        "target_capture_sha256": new_capture_sha,
        "source_search_sha256": file_sha256(search_path),
        "retargeted_search_sha256": file_sha256(output_path),
        "model_sha256": new_capture["model_sha256"],
        "layers": len(new_layers),
        "validation_selection_sha256": retargeted["validation_selection_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-capture", type=Path, required=True)
    parser.add_argument("--new-capture", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = retarget_search(args.old_capture, args.new_capture, args.search, args.output)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
