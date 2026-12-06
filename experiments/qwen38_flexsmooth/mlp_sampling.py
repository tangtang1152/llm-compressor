"""Task-balanced, document-balanced, discrete-token sampling for Qwen MLP C/D.

The model still receives each selected document as a complete sequence. Sampling
happens only inside activation hooks, after the full causal forward has produced
contextualized hidden states. No token is forwarded in isolation.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import random
import re
from pathlib import Path
from typing import Any

TASK_TYPES = ("general", "math", "code", "long_text")
TASK_LABELS = {
    "general": "General knowledge and instruction",
    "math": "Math and logical reasoning",
    "code": "Code and programming",
    "long_text": "Long-context text",
}
_METADATA_FIELDS = (
    "task_type", "task_category", "category", "domain", "task", "dataset_type",
    "dataset_name", "dataset", "source_dataset", "source_name", "source", "corpus",
    "collection", "sample_id",
)


def _normalise_text(value: Any) -> str:
    if value is None or isinstance(value, (dict, list, tuple)):
        return ""
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def normalize_task_type(value: Any) -> str | None:
    """Map explicit task/dataset labels to the four frozen experiment strata."""
    raw = str(value).strip().lower() if value is not None else ""
    if any(token in raw for token in ("长文本", "长文档", "长上下文")):
        return "long_text"
    if any(token in raw for token in ("代码", "编程")):
        return "code"
    if any(token in raw for token in ("数学", "逻辑推理", "逻辑")):
        return "math"
    if any(token in raw for token in ("通用知识", "通用指令", "指令跟随", "常识")):
        return "general"
    text = _normalise_text(value)
    if not text:
        return None
    tokens = set(text.split("_"))

    long_aliases = {
        "long", "long_text", "longtext", "long_context", "long_document", "longbench",
        "qasper", "hotpotqa", "govreport", "multifieldqa", "narrativeqa", "passage_retrieval",
    }
    code_aliases = {
        "code", "coding", "programming", "humaneval", "mbpp", "codeforces", "leetcode",
        "apps", "bigcodebench",
    }
    math_aliases = {
        "math", "mathematics", "reasoning", "logical_reasoning", "logic", "gsm8k", "aime",
        "mathqa", "arithmetic", "mmlu_math",
    }
    general_aliases = {
        "general", "general_knowledge", "knowledge", "instruction", "instructions",
        "instruction_following", "commonsense", "alpaca", "sharegpt", "general_qa",
    }

    # Check the most specific strata first. Substring matching handles names such
    # as LongBench_Qasper and GSM8K_train without relying on sample ordering.
    if text in long_aliases or any(alias in text for alias in long_aliases if "_" not in alias):
        return "long_text"
    if tokens & {"longbench", "qasper", "hotpotqa", "govreport", "multifieldqa", "narrativeqa"}:
        return "long_text"
    if text in code_aliases or tokens & code_aliases:
        return "code"
    if text in math_aliases or tokens & math_aliases:
        return "math"
    if text in general_aliases or tokens & general_aliases:
        return "general"
    # Common compound labels used in prepared corpora.
    if "long" in tokens and ("text" in tokens or "context" in tokens or "document" in tokens):
        return "long_text"
    if "longbench" in text or "long_context" in text or "long_document" in text:
        return "long_text"
    if "code" in text or "programming" in text or "coding" in text:
        return "code"
    if "math" in text or "gsm8k" in text or "aime" in text or "reasoning" in text or "logic" in text:
        return "math"
    if "general" in text or "instruction" in text or "knowledge" in text or "commonsense" in text:
        return "general"
    return None


def _metadata_for_row(row: dict) -> dict:
    nested = row.get("metadata")
    result = {key: row.get(key) for key in _METADATA_FIELDS if key in row}
    if isinstance(nested, dict):
        for key in _METADATA_FIELDS:
            if key in nested and key not in result:
                result[key] = nested[key]
    return result


def _read_jsonl_rows(dataset_dir: Path, split: str) -> list[dict]:
    path = Path(dataset_dir) / "processed" / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty prepared split: {path}")
    ids = [str(row.get("sample_id", "")) for row in rows]
    if any(not sample_id for sample_id in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"Missing or duplicate sample_id in {path}")
    return rows


def _load_task_map(path: Path | None, split: str) -> tuple[dict[str, Any], str | None]:
    if path is None:
        return {}, None
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Task map must be a JSON object")
    if split in payload:
        mapping = payload[split]
    else:
        mapping = payload
    if not isinstance(mapping, dict):
        raise ValueError(f"Task map section {split!r} must be an object")
    return {str(key): value for key, value in mapping.items()}, hashlib.sha256(path.read_bytes()).hexdigest()


def load_task_categories(
    dataset_dir: Path, split: str, task_map_path: Path | None = None,
) -> tuple[dict[str, str], str | None]:
    """Resolve each prepared sample to one of the four task strata.

    Explicit per-sample task-map values override inferred row metadata. If a row
    cannot be classified, fail with the missing IDs instead of silently guessing.
    """
    rows = _read_jsonl_rows(dataset_dir, split)
    explicit, task_map_sha = _load_task_map(task_map_path, split)
    categories: dict[str, str] = {}
    missing: list[dict] = []
    for row in rows:
        sample_id = str(row["sample_id"])
        mapped = explicit.get(sample_id)
        if isinstance(mapped, dict):
            mapped = mapped.get("task_type", mapped.get("category"))
        category = normalize_task_type(mapped)
        if category is None:
            metadata = _metadata_for_row(row)
            for field in _METADATA_FIELDS:
                category = normalize_task_type(metadata.get(field))
                if category is not None:
                    break
        if category is None:
            missing.append({"sample_id": sample_id, "metadata": _metadata_for_row(row)})
        else:
            categories[sample_id] = category
    if missing:
        preview = missing[:12]
        raise ValueError(
            f"Could not classify {len(missing)}/{len(rows)} {split} samples into {TASK_TYPES}. "
            f"Inspect processed/{split}.jsonl metadata or provide --task-map. Missing examples: {preview}"
        )
    return categories, task_map_sha


def write_task_map_template(dataset_dir: Path, output: Path) -> Path:
    """Write a split-scoped task-map template with source metadata for manual labeling."""
    payload = {}
    for split in ("calibration", "validation"):
        rows = _read_jsonl_rows(dataset_dir, split)
        payload[split] = {
            str(row["sample_id"]): {
                "task_type": None,
                "metadata": _metadata_for_row(row),
                "num_tokens": row.get("num_tokens"),
            }
            for row in rows
        }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output


def _stable_seed(seed: int, split: str, task_type: str, sample_id: str) -> int:
    value = f"{seed}|{split}|{task_type}|{sample_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def _allocate_equal_document_counts(
    documents: list[dict], quota: int, seed: int, split: str, task_type: str,
) -> dict[str, int]:
    """Water-fill a task quota evenly over documents, capped by each doc length."""
    if quota < 1 or not documents:
        raise ValueError(f"No documents available for task type {task_type}")
    total_capacity = sum(int(row["length"]) for row in documents)
    if total_capacity < quota:
        raise ValueError(
            f"Task {task_type} has only {total_capacity} available tokens; needs {quota}"
        )
    rng = random.Random(_stable_seed(seed, split, task_type, "document-allocation"))
    order = list(range(len(documents)))
    rng.shuffle(order)
    rank = {index: position for position, index in enumerate(order)}
    heap = [(0, rank[index], index) for index in range(len(documents))]
    heapq.heapify(heap)
    allocated = [0] * len(documents)
    for _ in range(quota):
        count, tie_rank, index = heapq.heappop(heap)
        count += 1
        allocated[index] = count
        if count < int(documents[index]["length"]):
            heapq.heappush(heap, (count, tie_rank, index))
    return {str(row["sample_id"]): allocated[index] for index, row in enumerate(documents) if allocated[index]}


def _stratified_positions(length: int, count: int, seed: int) -> list[int]:
    """Choose one discrete position per equal-width bin spanning the whole document."""
    if not 0 < count <= length:
        raise ValueError(f"Invalid per-document sample count {count}/{length}")
    rng = random.Random(seed)
    positions = []
    for index in range(count):
        start = (index * length) // count
        end = ((index + 1) * length) // count
        if end <= start:
            raise AssertionError("Stratified sampling produced an empty position bin")
        positions.append(rng.randrange(start, end))
    if len(set(positions)) != count:
        raise AssertionError("Stratified positions must be unique")
    return sorted(positions)


def task_balanced_selection(
    samples: list[dict],
    categories: dict[str, str],
    total_budget: int = 2048,
    seed: int = 42,
    split: str = "calibration",
) -> tuple[dict, list[dict], list[list[int]]]:
    """Return an equal-task, equal-document, full-document discrete sample plan.

    `samples` use the existing contiguous-offset manifest format. The returned
    sample manifest offsets/lengths refer to the selected-row matrices consumed by
    Search/Block Forward; `source_offset`, `source_length` and `selected_positions`
    retain the original document coordinates for provenance.
    """
    if total_budget < len(TASK_TYPES) or total_budget % len(TASK_TYPES):
        raise ValueError(f"Token budget must be divisible by {len(TASK_TYPES)} task types")
    if not samples:
        raise ValueError("Cannot sample an empty split")
    requested_budget = total_budget // len(TASK_TYPES)
    available = dict.fromkeys(TASK_TYPES, 0)
    seen_ids: set[str] = set()
    cursor = 0
    for sample in samples:
        sample_id = str(sample["sample_id"])
        length = int(sample["length"])
        offset = int(sample["offset"])
        if sample_id in seen_ids or length <= 0 or offset != cursor:
            raise ValueError("Sample IDs must be unique and offsets contiguous with positive lengths")
        if sample_id not in categories or categories[sample_id] not in TASK_TYPES:
            raise ValueError(f"Missing/invalid task category for {sample_id}")
        available[categories[sample_id]] += length
        seen_ids.add(sample_id)
        cursor += length
    if not seen_ids.issubset(categories):
        raise ValueError(f"Task metadata missing sample IDs: {sorted(seen_ids - set(categories))[:12]}")

    quota = min(requested_budget, min(available.values()))
    if quota == 0:
        raise ValueError(f"Cannot balance {split}: empty task stratum in {available}")

    per_task_allocations: dict[str, dict[str, int]] = {}
    for task_type in TASK_TYPES:
        documents = [sample for sample in samples if categories[str(sample["sample_id"])] == task_type]
        allocation = _allocate_equal_document_counts(documents, quota, seed, split, task_type)
        per_task_allocations[task_type] = allocation

    selected_samples: list[dict] = []
    positions_by_sample: list[list[int]] = []
    selected_ids: list[str] = []
    selected_global_indices: list[int] = []
    task_counts = {task_type: 0 for task_type in TASK_TYPES}
    document_counts = {task_type: 0 for task_type in TASK_TYPES}
    output_offset = 0

    for sample in samples:
        sample_id = str(sample["sample_id"])
        task_type = categories[sample_id]
        count = per_task_allocations[task_type].get(sample_id, 0)
        if count == 0:
            continue
        source_length = int(sample["length"])
        positions = _stratified_positions(
            source_length, count, _stable_seed(seed, split, task_type, sample_id)
        )
        row = {
            "sample_id": sample_id,
            "token_sha256": str(sample["token_sha256"]),
            "offset": output_offset,
            "length": count,
            "task_type": task_type,
            "source_split": str(sample.get("source_split", split)),
            "source_offset": int(sample["offset"]),
            "source_length": source_length,
            "selected_positions": positions,
            "selected_positions_sha256": hashlib.sha256(
                json.dumps(positions, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
        selected_samples.append(row)
        positions_by_sample.append(positions)
        output_offset += count
        task_counts[task_type] += count
        document_counts[task_type] += 1
        selected_global_indices.extend(int(sample["offset"]) + position for position in positions)
        selected_ids.extend(f"{sample['token_sha256']}:{position}" for position in positions)

    if output_offset != quota * len(TASK_TYPES) or any(task_counts[t] != quota for t in TASK_TYPES):
        raise AssertionError(f"Task-balanced selection did not meet exact quotas: {task_counts}")
    selection = {
        "policy": "task_equal_document_equal_stratified_discrete_v1",
        "split": split,
        "seed": int(seed),
        "total_rows": cursor,
        "budget": output_offset,
        "budget_policy": "per_split_min_capacity_v1",
        "requested_budget": requested_budget,
        "effective_budget": quota,
        "available_tokens_per_task": available,
        "selected_tokens_per_document": {
            sid: per_task_allocations[categories[sid]].get(sid, 0) for sid in sorted(seen_ids)
        },
        "tokens_per_task": int(quota),
        "task_types": list(TASK_TYPES),
        "task_counts": task_counts,
        "document_counts": document_counts,
        "indices": selected_global_indices,
        "ids": selected_ids,
        "indices_sha256": hashlib.sha256(
            json.dumps(selected_global_indices, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "ids_sha256": hashlib.sha256(
            json.dumps(selected_ids, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "documents": [
            {
                "sample_id": row["sample_id"],
                "token_sha256": row["token_sha256"],
                "task_type": row["task_type"],
                "source_split": row["source_split"],
                "source_length": row["source_length"],
                "selected_tokens": row["length"],
                "selected_positions": row["selected_positions"],
                "selected_positions_sha256": row["selected_positions_sha256"],
            }
            for row in selected_samples
        ],
    }
    return selection, selected_samples, positions_by_sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Write a task-map template for prepared dataset rows")
    inspect.add_argument("--dataset-dir", type=Path, required=True)
    inspect.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        path = write_task_map_template(args.dataset_dir, args.output)
        print(f"Task-map template written: {path}")


if __name__ == "__main__":
    main()
