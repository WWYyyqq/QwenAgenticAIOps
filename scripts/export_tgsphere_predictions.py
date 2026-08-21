#!/usr/bin/env python3
"""Export a label-free runtime artifact from a fixed TGSphere result directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def artifact_scope(config: dict[str, object]) -> str:
    return (
        "formal_candidate"
        if config.get("evaluation_mode") == "final_test"
        and not config.get("max_train_windows")
        and not config.get("max_case_windows")
        else "smoke"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--allowed-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--algorithm-version", default="main_TCS_v1")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    allowed_root = Path(args.allowed_root).resolve()
    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not run_dir.is_relative_to(allowed_root):
        parser.error("run directory escapes --allowed-root")
    source = {
        "config": run_dir / "params.json",
        "predictions": run_dir / "test_predictions.csv",
        "checkpoint": run_dir / "temporal_svdd_model.pt",
        "split": run_dir / "split_manifest.json",
    }
    missing = [str(path) for path in source.values() if not path.is_file()]
    if missing:
        parser.error("missing source artifacts: " + ", ".join(missing))
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    manifest_path = output_dir / "artifact_manifest.json"
    if not args.overwrite and (predictions_path.exists() or manifest_path.exists()):
        parser.error("output exists; pass --overwrite to replace it")

    config = read_json(source["config"])
    split_manifest = read_json(source["split"])
    records = split_manifest.get("records")
    if not isinstance(records, list):
        parser.error("split manifest has no records list")
    split_records_sha256 = split_manifest.get("manifest_sha256")
    if not isinstance(split_records_sha256, str):
        parser.error("split manifest has no canonical records hash")
    if config.get("split_manifest_sha256") != split_records_sha256:
        parser.error("run config and split manifest canonical hashes disagree")
    test_identity: dict[str, dict[str, object]] = {}
    for record in records:
        if not isinstance(record, dict) or record.get("split") != "test":
            continue
        sample_id = str(record["sample_id"])
        tokens = sample_id.rsplit("-", 3)
        is_case = len(tokens) == 4 and tokens[-3] == "case"
        case_id = int(tokens[-2]) if is_case else None
        case_timestamp = int(tokens[-1]) if is_case else None
        test_identity[sample_id] = {
            "window_start": int(record["window_start"]),
            "window_end": int(record["window_end"]),
            "case_id": int(case_id) if case_id is not None else None,
            "case_timestamp": case_timestamp,
        }

    exported: list[dict[str, object]] = []
    with source["predictions"].open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "score", "prediction"}
        if not required.issubset(reader.fieldnames or []):
            parser.error("test_predictions.csv lacks sample_id/score/prediction")
        for row in reader:
            sample_id = row["sample_id"]
            identity = test_identity.get(sample_id)
            if identity is None:
                parser.error(f"prediction is absent from test split: {sample_id}")
            exported.append(
                {
                    "sample_id": sample_id,
                    "score": float(row["score"]),
                    "detected": bool(int(row["prediction"])),
                    **identity,
                }
            )
    if set(test_identity) != {item["sample_id"] for item in exported}:
        parser.error("prediction IDs do not exactly match the test split")
    split_summary = config.get("split_summary")
    expected_count = (
        split_summary.get("test", {}).get("samples")
        if isinstance(split_summary, dict)
        else None
    )
    if expected_count is not None and int(expected_count) != len(exported):
        parser.error("prediction count disagrees with run config test summary")
    exported.sort(key=lambda item: (int(item["window_start"]), str(item["sample_id"])))
    predictions_path.write_text(
        "".join(json.dumps(item, sort_keys=True, allow_nan=False) + "\n" for item in exported),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "tgsphere-anomaly-artifact/v1",
        "algorithm": "tgsphere",
        "algorithm_version": args.algorithm_version,
        "dataset": str(config.get("dataset") or "unknown"),
        "artifact_scope": artifact_scope(config),
        "protocol_version": str(config.get("protocol_version") or "unknown"),
        "split_seed": int(config["split_seed"]),
        "random_seed": int(config["random_seed"]),
        "threshold_source": str(config["threshold_source"]),
        "threshold_percentile": float(config["threshold_percentile"]),
        "run_config_sha256": sha256(source["config"]),
        "source_predictions_sha256": sha256(source["predictions"]),
        "predictions_sha256": sha256(predictions_path),
        "checkpoint_sha256": sha256(source["checkpoint"]),
        "split_manifest_sha256": sha256(source["split"]),
        "split_records_sha256": split_records_sha256,
        "prediction_count": len(exported),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"exported {len(exported)} label-free predictions to {output_dir}")


if __name__ == "__main__":
    main()
