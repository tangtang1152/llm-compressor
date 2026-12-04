import torch

from experiments.qwen38_flexsmooth.mlp_search import (
    coordinate_grid,
    make_tasks,
    task_key,
)
from experiments.qwen38_flexsmooth.mlp_storage import (
    object_hash,
    selected_local_positions,
    systematic_selection,
    tensor_hash,
)


def test_systematic_selection_and_local_positions():
    samples = [
        {"offset": 0, "length": 5, "token_sha256": "a" * 64},
        {"offset": 5, "length": 7, "token_sha256": "b" * 64},
    ]
    selection = systematic_selection(samples, 6)
    assert selection["budget"] == 6
    assert len(selection["indices"]) == 6
    local = selected_local_positions(samples, selection["indices"])
    assert sum(map(len, local)) == 6
    assert sorted(i + (0 if sample == 0 else 5) for sample, positions in enumerate(local) for i in positions) == selection["indices"]


def test_search_tasks_cover_64_layers_two_mappings_two_objectives():
    tasks = make_tasks(range(64), ("C", "D"))
    assert len(tasks) == 256
    assert len({(t["mapping"], t["objective"]) for t in tasks}) == 256
    assert tasks[0]["mapping"] == "C/layer-00"
    assert task_key("D", 63) == "D/layer-63"


def test_alpha_beta_candidate_count_is_42():
    assert len(coordinate_grid()) == 42
    assert coordinate_grid()[0] == (0.0, 1.0)
    assert coordinate_grid()[20] == (1.0, 0.0)
    assert coordinate_grid(best_alpha=0.35)[21] == (0.35, 0.0)
    assert coordinate_grid(best_alpha=0.35)[-1] == (0.35, 1.0)


def test_tensor_hash_is_stable_for_bf16():
    value = torch.arange(16, dtype=torch.float32).to(torch.bfloat16)
    assert tensor_hash(value) == tensor_hash(value.clone())
    assert object_hash({"x": 1, "y": [2, 3]}) == object_hash({"y": [2, 3], "x": 1})
