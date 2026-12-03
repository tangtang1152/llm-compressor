import json
from pathlib import Path

from experiments.qwen38_flexsmooth.ov_report import build_report
from experiments.qwen38_flexsmooth.storage import file_sha256, object_hash


def test_report_preserves_scope_and_both_equivalence_checks(tmp_path):
    capture_dir = tmp_path / "capture"
    block_dir = tmp_path / "block"
    output_dir = tmp_path / "report"
    capture_dir.mkdir()
    block_dir.mkdir()
    manifest = dict(schema=2, kind="qwen38-full-attention-ov", layers={"3": {}})
    manifest["manifest_sha256"] = object_hash(manifest)
    manifest_path = capture_dir / "ov_capture.json"
    manifest_path.write_text(json.dumps(manifest))
    capture_sha = file_sha256(manifest_path)

    summary = [
        dict(mode="NoSmooth", proxy="MXFP8", nmse=0.04, nrmse=0.2,
             cosine_similarity=0.99, max_abs=0.1),
        dict(mode="NoSmooth", proxy="MXFP4", nmse=0.16, nrmse=0.4,
             cosine_similarity=0.95, max_abs=0.5),
    ]
    for scope in ("o-only", "v-plus-o"):
        for strategy in ("A", "B"):
            for proxy in ("MXFP8", "MXFP4"):
                for objective in ("W-only", "W+A"):
                    summary.append(dict(
                        strategy=strategy, scope=scope, proxy=proxy,
                        objective=objective, nmse=0.03, nrmse=0.1732,
                        cosine_similarity=0.995, max_abs=0.08,
                    ))
    packet = dict(
        schema=2,
        kind="qwen38-full-attention-ov-block-forward",
        ov_capture_sha256=capture_sha,
        result=dict(
            mapping=dict(layer=3),
            summary=summary,
            bf16_equivalence=[dict(strategy="A", scope="o-only", nrmse=0.001, max_abs=0.01)],
            fp32_equivalence=[dict(strategy="B", scope="v-plus-o", nrmse=1e-7, max_abs=1e-6)],
            search_diagnostics=[dict(arm="B/v-plus-o/MXFP8/W-only", search_to_applied_nrmse_gap=0.0)],
        ),
    )
    (block_dir / "layer-03.json").write_text(json.dumps(packet))
    result = build_report(capture_dir, block_dir, output_dir)
    assert Path(result["fp32_equivalence_csv"]).is_file()
    assert "scope" in Path(result["summary_csv"]).read_text().splitlines()[0]
    assert "v-plus-o" in Path(result["summary_csv"]).read_text()
    assert "search_to_applied_nrmse_gap" in Path(result["search_diagnostics_csv"]).read_text()
