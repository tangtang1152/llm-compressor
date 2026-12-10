import unittest

from experiments.qwen38_flexsmooth.search_timing_ablation import (
    OBJECTIVES,
    _time_search,
    evenly_spaced_indices,
    operation_counts,
)


class SearchTimingAblationTests(unittest.TestCase):
    def test_evenly_spaced_selection_is_deterministic_and_unique(self):
        indices = evenly_spaced_indices(4096, 1024)
        self.assertEqual(len(indices), 1024)
        self.assertEqual(len(set(indices)), 1024)
        self.assertEqual(indices, evenly_spaced_indices(4096, 1024))
        self.assertEqual(indices[0], 2)
        self.assertEqual(indices[-1], 4094)

    def test_operation_counts_include_w_only_cache_benefit(self):
        w_only = operation_counts(4096, 5120, 128, 256, False)
        self.assertEqual(w_only["activation_scale_and_device_transfer_calls"], 32)
        self.assertEqual(w_only["activation_qdq_calls"], 0)
        self.assertEqual(w_only["weight_scale_transfer_qdq_calls"], 20)
        self.assertEqual(w_only["gemm_calls"], 640)
        w_a = operation_counts(4096, 5120, 128, 256, True)
        self.assertEqual(w_a["activation_qdq_calls"], 32)

    def test_both_objectives_use_two_stage_search(self):
        from unittest.mock import patch
        import torch
        from .search import QwenObjective

        rng = torch.Generator().manual_seed(42)
        x, w = [torch.randn(n, 32, generator=rng).bfloat16() for n in (12, 8)]
        obj = QwenObjective(x, w, "cpu", 4, 4, cache_on=True)
        grid = [i / 20 for i in range(21)]
        for _, active in OBJECTIVES:
            with patch.object(obj, "assess", wraps=obj.assess) as assess:
                run = _time_search(obj, active)
            self.assertEqual(assess.call_count, 44)  # 42 candidates and two winner checks
            self.assertTrue(all(call.args[1:] == ("MXFP4", active) for call in assess.call_args_list))
            candidates = run["candidates"]
            first = [(c["alpha"], c["beta"]) for c in candidates[:21]]
            second = [(c["alpha"], c["beta"]) for c in candidates[21:]]
            self.assertEqual(first, [(a, 1.0 - a) for a in grid])
            self.assertEqual(second, [(run["winner"]["alpha"], b) for b in grid])
            self.assertEqual(run["winner"]["loss"], min(row["loss"] for row in run["candidates"]))


if __name__ == "__main__":
    unittest.main()
