"""Compare 42-candidate curves for CPU-FP64 and device-FP32 reductions."""
import argparse
from pathlib import Path

import torch

from .parallel_search import load_view, read
from .runner_stages import publish
from .search import QwenObjective


def compare(root, name, device):
    manifest = read(root / "run_manifest.json")
    view = load_view(root, manifest, name)
    source = view["calibration"]
    indices = [(2*k+1)*len(source)//64 for k in range(32)]
    obj = QwenObjective(source[indices], view["weight"], device, batch=16, rows=1024)
    arms = []
    for proxy in ("MXFP8", "MXFP4"):
        for activation in (False, True):
            paths = []
            for experimental in (False, True):
                obj.device_reduce = experimental
                result = obj.search(proxy, activation)
                paths.append(dict(alpha=result["alpha"], beta=result["beta"],
                                  candidates=result["candidates"], seconds=result["search_seconds"]))
            ref, new = paths
            left = torch.tensor([r["loss"] for r in ref["candidates"]], dtype=torch.float64)
            right = torch.tensor([r["loss"] for r in new["candidates"]], dtype=torch.float64)
            same_grid = all((x["alpha"],x["beta"])==(y["alpha"],y["beta"])
                            for x,y in zip(ref["candidates"],new["candidates"],strict=True))
            arms.append(dict(proxy=proxy, objective="W+A" if activation else "W-only",
                             same_grid=same_grid, max_abs_loss_delta=(left-right).abs().max().item(),
                             within_tolerance=torch.allclose(left,right,rtol=1e-5,atol=1e-8),
                             same_rank=torch.equal(left.argsort(stable=True), right.argsort(stable=True)),
                             same_selection=(ref["alpha"],ref["beta"])==(new["alpha"],new["beta"]),
                             cpu_fp64=ref, device_fp32=new))
    return dict(mapping=name, capture_sha256=manifest["math"]["capture_sha256"],
                selection_sha256=manifest["math"]["selection_sha256"], selected_view_rows=indices,
                width=source.shape[1], weight_rows=len(view["weight"]), atol=1e-8, rtol=1e-5,
                rank_policy="exact stable order", arms=arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--mapping",default="model.language_model.layers.3.input_layernorm")
    p.add_argument("--device",default="npu:0")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.device.startswith("npu"):
        torch.npu.set_device(args.device)
    publish(args.output,compare(args.run,args.mapping,args.device))
