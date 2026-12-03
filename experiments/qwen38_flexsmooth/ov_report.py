"""Build an A/B comparison report from per-layer native OV Block Forward results."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from .storage import file_sha256


def build_report(ov_capture_dir: Path, block_dir: Path, output_dir: Path, allow_partial=False):
    ov_capture_dir, block_dir, output_dir = (
        Path(ov_capture_dir),
        Path(block_dir),
        Path(output_dir),
    )
    capture = json.loads((ov_capture_dir / "ov_capture.json").read_text())
    if capture.get("kind") != "qwen38-full-attention-ov":
        raise ValueError("Invalid OV capture manifest")
    expected_capture_sha = file_sha256(ov_capture_dir / "ov_capture.json")
    expected_layers = sorted(int(x) for x in capture["layers"])
    per_layer = []
    equivalence = []
    completed = []

    for layer in expected_layers:
        path = block_dir / f"layer-{layer:02d}.json"
        if not path.exists():
            if allow_partial:
                continue
            raise FileNotFoundError(f"Missing Block Forward result: {path}")
        packet = json.loads(path.read_text())
        if (
            packet.get("kind") != "qwen38-full-attention-ov-block-forward"
            or packet.get("ov_capture_sha256") != expected_capture_sha
            or packet.get("result", {}).get("mapping", {}).get("layer") != layer
        ):
            raise ValueError(f"Invalid Block Forward result: {path}")
        completed.append(layer)
        summary = packet["result"]["summary"]
        baseline = {
            row["proxy"]: row
            for row in summary
            if row.get("mode") == "NoSmooth"
        }
        for row in summary:
            if "strategy" not in row:
                continue
            proxy, objective, strategy = (
                row["proxy"],
                row["objective"],
                row["strategy"],
            )
            base = baseline[proxy]
            per_layer.append(
                dict(
                    layer=layer,
                    proxy=proxy,
                    objective=objective,
                    strategy=strategy,
                    nmse=row["nmse"],
                    nrmse=row["nrmse"],
                    baseline_nmse=base["nmse"],
                    baseline_nrmse=base["nrmse"],
                    delta_nmse=row["nmse"] - base["nmse"],
                    delta_nrmse=row["nrmse"] - base["nrmse"],
                    improved_vs_nosmooth=row["nmse"] < base["nmse"],
                    cosine_similarity=row["cosine_similarity"],
                    max_abs=row["max_abs"],
                )
            )
        for row in packet["result"].get("bf16_equivalence", []):
            equivalence.append(
                dict(layer=layer, strategy=row["strategy"], nmse=row["nmse"],
                     nrmse=row["nrmse"], max_abs=row["max_abs"])
            )

    if not completed:
        raise ValueError("No completed OV Block Forward layers found")

    grouped = {}
    for row in per_layer:
        grouped.setdefault((row["proxy"], row["objective"], row["strategy"]), []).append(row)
    summary_rows = []
    for (proxy, objective, strategy), rows in sorted(grouped.items()):
        summary_rows.append(
            dict(
                proxy=proxy,
                objective=objective,
                strategy=strategy,
                layers=len(rows),
                mean_layer_nmse=statistics.mean(r["nmse"] for r in rows),
                mean_layer_nrmse=statistics.mean(r["nrmse"] for r in rows),
                median_layer_nrmse=statistics.median(r["nrmse"] for r in rows),
                mean_delta_nmse=statistics.mean(r["delta_nmse"] for r in rows),
                mean_delta_nrmse=statistics.mean(r["delta_nrmse"] for r in rows),
                improved_layers=sum(r["improved_vs_nosmooth"] for r in rows),
                total_layers=len(rows),
            )
        )
    eq_summary = []
    if equivalence:
        for strategy in ("A", "B"):
            rows = [r for r in equivalence if r["strategy"] == strategy]
            if rows:
                eq_summary.append(
                    dict(
                        strategy=strategy,
                        layers=len(rows),
                        mean_nrmse=statistics.mean(r["nrmse"] for r in rows),
                        max_nrmse=max(r["nrmse"] for r in rows),
                        max_abs=max(r["max_abs"] for r in rows),
                    )
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    per_path = output_dir / "ov_ab_per_layer.csv"
    summary_path = output_dir / "ov_ab_summary.csv"
    eq_path = output_dir / "ov_bf16_equivalence.csv"
    _write_csv(per_path, per_layer)
    _write_csv(summary_path, summary_rows)
    _write_csv(eq_path, equivalence)

    lines = [
        "# Qwen3.8 Full-Attention V/O A/B comparison",
        "",
        f"Completed layers: {completed}",
        "",
        (
            "Mean/median values below are equal-weighted across layers, "
            "not pooled token-level metrics."
        ),
        "",
        "|Proxy|Objective|Strategy|Mean layer NRMSE|Mean ΔNRMSE vs NoSmooth|Improved layers|",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"|{row['proxy']}|{row['objective']}|{row['strategy']}|"
            f"{row['mean_layer_nrmse']:.8g}|{row['mean_delta_nrmse']:.8g}|"
            f"{row['improved_layers']}/{row['total_layers']}|"
        )
    if eq_summary:
        lines.extend(
            [
                "",
                "## BF16 transform-only equivalence",
                "",
                "|Strategy|Layers|Mean NRMSE|Max NRMSE|Max absolute error|",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in eq_summary:
            lines.append(
                f"|{row['strategy']}|{row['layers']}|"
            f"{row['mean_nrmse']:.8g}|"
                f"{row['max_nrmse']:.8g}|{row['max_abs']:.8g}|"
            )
    (output_dir / "ov_ab_summary.md").write_text("\n".join(lines) + "\n")
    return dict(
        completed_layers=completed,
        per_layer_csv=str(per_path),
        summary_csv=str(summary_path),
        equivalence_csv=str(eq_path),
        summary_markdown=str(output_dir / "ov_ab_summary.md"),
    )


def _write_csv(path: Path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--ov-capture", type=Path, required=True)
    parser.add_argument("--block-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    build_report(
        args.ov_capture, args.block_dir, args.output, allow_partial=args.allow_partial
    )


if __name__ == "__main__":
    main()
