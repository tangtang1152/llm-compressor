"""Sequential CPU/disk-offload capture for the Qwen3.8 text decoder."""

import torch
from torch.fx import Graph

from compressed_tensors.offload import disable_offloading, set_onload_device
from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.modeling.moe.context import get_calibrate_all_experts_flag
from llmcompressor.pipelines.cache import IntermediatesCache
from llmcompressor.pipelines.sequential.helpers import Subgraph, trace_subgraphs
from llmcompressor.utils.helpers import calibration_forward_context

from experiments.flexsmooth_proxy.offload import loader_options
from llmcompressor.modifiers.transform.flex_smooth.qwen35 import QWEN35_LAYER_ROOT


def _layer_index(source: str) -> int:
    prefix = QWEN35_LAYER_ROOT + "."
    if not source.startswith(prefix):
        raise ValueError(f"Unexpected Qwen mapping source path: {source}")
    index = source[len(prefix) :].split(".", 1)[0]
    if not index.isdecimal():
        raise ValueError(f"Invalid Qwen layer index in mapping source: {source}")
    return int(index)


def capture_prefix(subgraphs, plan):
    """Keep the sequential graph prefix through the last requested decoder layer."""
    required = {
        f"{QWEN35_LAYER_ROOT}.{_layer_index(mapping.source)}" for mapping in plan
    }
    calls = {name: [] for name in required}
    for subgraph_index, subgraph in enumerate(subgraphs):
        for node in subgraph.graph.nodes:
            if node.op == "call_module" and str(node.target) in calls:
                calls[str(node.target)].append((subgraph_index, node))

    if not calls or any(len(nodes) != 1 for nodes in calls.values()):
        missing = {name: len(nodes) for name, nodes in calls.items()}
        raise ValueError(
            "Qwen capture graph must call each selected decoder layer exactly "
            f"once: {missing}"
        )

    stop = max(nodes[0][0] for nodes in calls.values())
    nodes = list(subgraphs[stop].graph.nodes)
    last = max(
        nodes.index(items[0][1])
        for items in calls.values()
        if items[0][0] == stop
    )
    graph, env = Graph(), {}
    for node in nodes[: last + 1]:
        env[node] = graph.node_copy(node, lambda old: env[old])
    graph.output({})
    graph.lint()
    prefix = subgraphs[:stop] + [Subgraph(graph, subgraphs[stop].input_names, set())]

    max_layer = max(_layer_index(mapping.source) for mapping in plan)
    for subgraph in prefix:
        for node in subgraph.graph.nodes:
            if node.op != "call_module":
                continue
            name = str(node.target)
            if name == "lm_head" or name.endswith(".lm_head"):
                raise ValueError(f"Qwen capture prefix unexpectedly includes {name}")
            if name.startswith(QWEN35_LAYER_ROOT + "."):
                index = name[len(QWEN35_LAYER_ROOT) + 1 :].split(".", 1)[0]
                if index.isdecimal() and int(index) > max_layer:
                    raise ValueError(
                        f"Qwen capture prefix runs beyond layer {max_layer}: {name}"
                    )
    return prefix


class QwenSequentialRunner:
    """Run one decoder layer at a time; child projection hooks remain observable."""

    def __init__(self, model, batches, plan, device):
        if get_calibrate_all_experts_flag():
            raise ValueError("moe_calibrate_all_experts must be False")
        self.model, self.device = model, torch.device(device)
        set_onload_device(model, self.device)
        targets = [r"re:^model\.language_model\.layers\.\d+$"]
        self.subgraphs = capture_prefix(
            trace_subgraphs(
                model,
                batches[0],
                targets,
                DatasetArguments().tracing_ignore,
            ),
            plan,
        )

    @torch.no_grad()
    def run(self, batches, before_batch):
        cache = IntermediatesCache.from_dataloader(
            batches, self.device, torch.device("cpu")
        )
        with calibration_forward_context(self.model):
            for index, subgraph in enumerate(self.subgraphs):
                with disable_offloading():
                    for batch in range(len(batches)):
                        before_batch(batch)
                        inputs = cache.fetch(batch, subgraph.input_names)
                        outputs = subgraph.forward(self.model, **inputs)
                        if index < len(self.subgraphs) - 1:
                            cache.update(batch, outputs)
                            cache.delete(batch, subgraph.consumed_names)
                        del inputs, outputs
                print(
                    f"qwen38 capture subgraph={index + 1}/{len(self.subgraphs)} "
                    f"batches={len(batches)}",
                    flush=True,
                )
