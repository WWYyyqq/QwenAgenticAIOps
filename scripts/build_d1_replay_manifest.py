#!/usr/bin/env python3
"""Build a compact, label-free D1 replay manifest from trusted DeepHunt data.

Run this script with the DeepHunt environment because unpickling the sample
graph objects requires its DGL and Torch versions. Only local, trusted pickle
files may be supplied. The output contains case IDs, timestamps, source hashes,
and bounded multi-modal deviation summaries; it never reads dataset labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

SCHEMA_VERSION = "d1-replay/v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_inside(path: str | Path, allowed_root: Path, label: str) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(allowed_root):
        raise ValueError(f"{label} escapes --trusted-root")
    if not resolved.is_file():
        raise ValueError(f"{label} is not a file: {resolved}")
    return resolved


def load_case_references(path: Path) -> list[tuple[int, int]]:
    """Read only identity fields from the REACR prediction index."""

    references: list[tuple[int, int]] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"case_id", "case_timestamp"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("case index requires case_id and case_timestamp")
        for row in reader:
            references.append((int(row["case_id"]), int(row["case_timestamp"])))
    if not references:
        raise ValueError("case index is empty")
    references.sort()
    ids = [case_id for case_id, _ in references]
    if len(set(ids)) != len(ids):
        raise ValueError("case index contains duplicate case IDs")
    return references


def modality_for(feature_index: int) -> str:
    """Map the published D1 130-dimensional layout into modality names."""

    if 0 <= feature_index <= 52 or 73 <= feature_index <= 129:
        return "metric"
    if 53 <= feature_index <= 61:
        return "trace"
    if 62 <= feature_index <= 72:
        return "log"
    raise ValueError(f"feature index is outside the D1 layout: {feature_index}")


def rounded(value: float) -> float:
    return round(float(value), 6)


def build(args: argparse.Namespace) -> dict[str, object]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Torch is required; run this builder with the trusted DeepHunt environment"
        ) from exc

    trusted_root = Path(args.trusted_root).resolve()
    samples_path = resolve_inside(args.samples, trusted_root, "samples pickle")
    node_hash_path = resolve_inside(args.node_hash, trusted_root, "node hash pickle")
    case_index_path = resolve_inside(args.case_index, trusted_root, "case index")

    # Pickle can execute code while loading. These paths are explicitly confined
    # to a user-declared trusted root and are never accepted by the runtime API.
    with samples_path.open("rb") as handle:
        samples = pickle.load(handle)  # noqa: S301
    with node_hash_path.open("rb") as handle:
        node_hash = pickle.load(handle)  # noqa: S301

    if not isinstance(samples, list) or not samples:
        raise ValueError("samples pickle must contain a non-empty list")
    if not isinstance(node_hash, dict) or not node_hash:
        raise ValueError("node hash pickle must contain a non-empty mapping")
    indices = sorted(int(value) for value in node_hash.values())
    if indices != list(range(len(indices))):
        raise ValueError("node hash indices must be contiguous from zero")
    index_to_entity = {int(index): str(entity) for entity, index in node_hash.items()}

    timestamps = [int(sample[0]) for sample in samples]
    if timestamps != sorted(timestamps) or len(set(timestamps)) != len(timestamps):
        raise ValueError("sample timestamps must be unique and sorted")
    features = torch.stack(
        [sample[2].detach().cpu().to(dtype=torch.float32) for sample in samples]
    )
    if features.ndim != 3:
        raise ValueError("sample features must have [time, entity, feature] shape")
    _, entity_count, feature_count = features.shape
    if entity_count != len(index_to_entity):
        raise ValueError("sample entity dimension does not match node hash")
    if feature_count != args.expected_feature_count:
        raise ValueError(
            f"expected {args.expected_feature_count} D1 features, found {feature_count}"
        )

    references = load_case_references(case_index_path)
    half_window = args.window_seconds // 2
    reference_cutoff = min(timestamp for _, timestamp in references) - half_window
    reference_indices = [
        index for index, timestamp in enumerate(timestamps) if timestamp < reference_cutoff
    ]
    if len(reference_indices) < args.minimum_reference_samples:
        raise ValueError(
            f"only {len(reference_indices)} reference samples precede the replay cases"
        )
    reference = features[reference_indices]
    reference_median = torch.median(reference, dim=0).values
    reference_scale = torch.median(
        torch.abs(reference - reference_median), dim=0
    ).values.mul(1.4826)
    reference_scale = torch.clamp(reference_scale, min=args.minimum_scale)

    cases: list[dict[str, object]] = []
    for case_id, case_timestamp in references:
        window_start = case_timestamp - half_window
        window_end = case_timestamp + half_window
        window_indices = [
            index
            for index, timestamp in enumerate(timestamps)
            if window_start <= timestamp < window_end
        ]
        if not window_indices:
            raise ValueError(f"case {case_id} has no samples in its replay window")
        window_mean = torch.mean(features[window_indices], dim=0)
        scores = torch.abs(window_mean - reference_median) / reference_scale
        scores = torch.nan_to_num(
            scores,
            nan=0.0,
            posinf=args.maximum_score,
            neginf=0.0,
        ).clamp(max=args.maximum_score)
        entity_scores, feature_indices = torch.max(scores, dim=1)
        top_count = min(args.top_entities, entity_count)
        top_scores, top_entities = torch.topk(entity_scores, k=top_count)

        anomalies: list[dict[str, object]] = []
        for score, entity_index in zip(  # noqa: B905 - DeepHunt builder runs on Python 3.9
            top_scores.tolist(), top_entities.tolist()
        ):
            feature_index = int(feature_indices[entity_index])
            anomalies.append(
                {
                    "entity": index_to_entity[int(entity_index)],
                    "modality": modality_for(feature_index),
                    "feature_index": feature_index,
                    "anomaly_score": rounded(score),
                    "window_mean": rounded(window_mean[entity_index, feature_index]),
                    "reference_median": rounded(
                        reference_median[entity_index, feature_index]
                    ),
                    "reference_scale": rounded(
                        reference_scale[entity_index, feature_index]
                    ),
                }
            )
        cases.append(
            {
                "case_id": case_id,
                "case_timestamp": case_timestamp,
                "window_start": window_start,
                "window_end": window_end,
                "sample_count": len(window_indices),
                "anomalies": anomalies,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": args.dataset,
        "window_seconds": args.window_seconds,
        "reference_cutoff": reference_cutoff,
        "reference_sample_count": len(reference_indices),
        "feature_count": int(feature_count),
        "entity_count": int(entity_count),
        "source": {
            "samples_sha256": sha256(samples_path),
            "node_hash_sha256": sha256(node_hash_path),
            "case_index_sha256": sha256(case_index_path),
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trusted-root",
        required=True,
        help="Root containing all trusted pickle and case-index inputs",
    )
    parser.add_argument("--samples", required=True)
    parser.add_argument("--node-hash", required=True)
    parser.add_argument("--case-index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="D1_raw_chain")
    parser.add_argument("--window-seconds", type=int, default=600)
    parser.add_argument("--top-entities", type=int, default=8)
    parser.add_argument("--expected-feature-count", type=int, default=130)
    parser.add_argument("--minimum-reference-samples", type=int, default=60)
    parser.add_argument("--minimum-scale", type=float, default=0.05)
    parser.add_argument("--maximum-score", type=float, default=100.0)
    args = parser.parse_args()
    if args.window_seconds < 60 or args.window_seconds > 3600:
        parser.error("--window-seconds must be between 60 and 3600")
    if args.window_seconds % 2:
        parser.error("--window-seconds must be even")
    if not 1 <= args.top_entities <= 20:
        parser.error("--top-entities must be between 1 and 20")
    if args.minimum_scale <= 0 or args.maximum_score <= 0:
        parser.error("score scale and maximum must be positive")

    manifest = build(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"exported {len(manifest['cases'])} label-free D1 replay cases to {output}"
    )


if __name__ == "__main__":
    main()
