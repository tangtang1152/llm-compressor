import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_replay_exposes_proxy_isolation_and_separate_output_root():
    source = (HERE / "three_mapping_replay.py").read_text()
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "proxy" in [arg.arg for arg in functions["search"].args.args]
    assert "output_root" in [arg.arg for arg in functions["search"].args.args]
    assert "output_root" in [arg.arg for arg in functions["evaluate"].args.args]
    assert "_attention_proxy_runs" in functions


def test_extension_is_mxfp4_only_and_reuses_capture():
    source = (HERE / "three_mapping_mxfp4.py").read_text()
    assert 'PROXY = "MXFP4"' in source
    assert '"MXFP8"' not in source
    assert "preflight(capture_root)" in source
    assert "packet_path(capture_root" in source
    assert "capture(" not in source


def test_frozen_search_contract():
    source = (HERE / "three_mapping_mxfp4.py").read_text()
    for token in ('"calibration": 16384', '"validation": 4096',
                  '"calibration": 4096', '"validation": 1024',
                  'ov_strategy="B"', 'ov_scopes=["o-only", "v-plus-o"]',
                  'candidates=42', 'cache_mib=2048'):
        assert token in source
