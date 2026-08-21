#!/usr/bin/env python3
"""Evaluate label-free anomaly exports against a TGSphere split manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qwen_agentic_aiops.evaluation.anomaly import (
    evaluate_anomaly,
    load_anomaly_prediction_jsonl,
    load_tgsphere_ground_truth,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--predictions", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--output")
    args = parser.parse_args()

    truth = load_tgsphere_ground_truth(args.split_manifest)
    results: dict[str, dict[str, object]] = {}
    for spec in args.predictions:
        if "=" not in spec:
            parser.error("--predictions must use NAME=PATH")
        name, path = spec.split("=", 1)
        if not name or name in results:
            parser.error(f"invalid or duplicate experiment name: {name!r}")
        metrics = evaluate_anomaly(truth, load_anomaly_prediction_jsonl(path))
        results[name] = metrics.model_dump(mode="json")
    rendered = json.dumps(results, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
