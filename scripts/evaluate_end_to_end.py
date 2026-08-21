#!/usr/bin/env python3
"""Evaluate the complete anomaly-gated Hybrid RCA replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qwen_agentic_aiops.evaluation.anomaly import load_tgsphere_ground_truth
from qwen_agentic_aiops.evaluation.end_to_end import (
    evaluate_end_to_end,
    load_end_to_end_jsonl,
)
from qwen_agentic_aiops.evaluation.rca import load_ground_truth_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tgsphere-split-manifest", required=True)
    parser.add_argument("--reacr-ground-truth-csv", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--entity-mapping")
    parser.add_argument("--output")
    args = parser.parse_args()
    catalog = None
    if args.entity_mapping:
        mapping = json.loads(Path(args.entity_mapping).read_text(encoding="utf-8"))
        if not isinstance(mapping, dict):
            raise ValueError("entity mapping must be a JSON object")
        catalog = set(mapping.values())
    metrics = evaluate_end_to_end(
        load_tgsphere_ground_truth(args.tgsphere_split_manifest),
        load_ground_truth_csv(args.reacr_ground_truth_csv),
        load_end_to_end_jsonl(args.predictions),
        entity_catalog=catalog,
    )
    rendered = metrics.model_dump_json(indent=2)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
