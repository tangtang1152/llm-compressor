"""Deterministic prefix view of validated, pre-tokenized documents."""

import hashlib
import json

from .storage import object_hash


def prefix_view(records, source_sha256, cap):
    if type(cap) is not int or cap < 1:
        raise ValueError("Validation cap must be a positive integer")
    retained, samples = [], []
    for sample_id, original_hash, ids in records:
        prefix = ids[:cap]
        digest = hashlib.sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest()
        retained.append((sample_id, digest, prefix))
        samples.append(dict(sample_id=sample_id, original_length=len(ids), retained_length=len(prefix),
                            dropped_length=len(ids)-len(prefix), original_token_sha256=original_hash,
                            retained_token_sha256=digest))
    if len({r[1] for r in retained}) != len(retained):
        raise ValueError("Prefix produced duplicate Validation document identities")
    source_tokens = sum(s["original_length"] for s in samples)
    retained_tokens = sum(s["retained_length"] for s in samples)
    manifest = dict(validation_sequence_policy="per_document_prefix_v1", max_validation_seq_len=cap,
                    label=f"Validation (per-document prefix capped at {cap:,} tokens)",
                    source_dataset_sha256=source_sha256, source_samples=len(records),
                    retained_samples=len(retained), source_tokens=source_tokens, retained_tokens=retained_tokens,
                    dropped_tokens=source_tokens-retained_tokens, samples=samples)
    return retained, dict(manifest, truncation_manifest_sha256=object_hash(manifest))
