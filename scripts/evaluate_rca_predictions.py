#!/usr/bin/env python3
"""Compare multiple label-free RCA prediction exports against offline labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qwen_agentic_aiops.evaluation.rca import (
    evaluate_rca,
    load_ground_truth_csv,
    load_prediction_jsonl,
)


def _group(value: str) -> tuple[str, Path]:
    try:
        name, path = value.split("=", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use GROUP=/path/to/predictions.jsonl") from exc
    if not name or not path:
        raise argparse.ArgumentTypeError("group name and path must be non-empty")
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth-csv", required=True)
    parser.add_argument(
        "--predictions",
        action="append",
        type=_group,
        required=True,
        help="Repeat as GROUP=/path/to/predictions.jsonl",
    )
    parser.add_argument("--entity-mapping")
    args = parser.parse_args()

    catalog = None
    if args.entity_mapping:
        mapping = json.loads(Path(args.entity_mapping).read_text(encoding="utf-8"))
        if not isinstance(mapping, dict):
            raise ValueError("entity mapping must be a JSON object")
        catalog = set(mapping.values())

    truth = load_ground_truth_csv(args.ground_truth_csv)
    results = {
        name: evaluate_rca(
            truth,
            load_prediction_jsonl(path),
            entity_catalog=catalog,
        ).model_dump(mode="json")
        for name, path in args.predictions
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
