#!/usr/bin/env python3
"""Validate artifact, identity, label-isolation, and optional Qwen contracts."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from qwen_agentic_aiops.config import Settings
from qwen_agentic_aiops.datasets.d1_replay import D1ReplayBackend
from qwen_agentic_aiops.integrations.dataset_bridge import load_dataset_bridge
from qwen_agentic_aiops.integrations.reacr import (
    REACRArtifactBackend,
    load_entity_mapping,
)
from qwen_agentic_aiops.integrations.tgsphere import TGSphereArtifactBackend
from qwen_agentic_aiops.llm.client import OpenAICompatibleClient


async def qwen_health(settings: Settings) -> bool:
    client = OpenAICompatibleClient(
        base_url=settings.qwen_base_url,
        api_key=settings.qwen_api_key,
        model=settings.qwen_model,
        timeout_seconds=settings.qwen_timeout_seconds,
        max_retries=settings.qwen_max_retries,
        temperature=settings.qwen_temperature,
    )
    return await client.health()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tgsphere-artifact", required=True)
    parser.add_argument("--tgsphere-allowed-root", required=True)
    parser.add_argument("--d1-manifest", required=True)
    parser.add_argument("--d1-allowed-root", required=True)
    parser.add_argument("--reacr-run-dir", required=True)
    parser.add_argument("--reacr-allowed-root", required=True)
    parser.add_argument("--reacr-mapping", required=True)
    parser.add_argument(
        "--dataset-bridge", default="configs/dataset-bridges/aiops-d1.json"
    )
    parser.add_argument("--dataset-bridge-allowed-root", default="configs")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--check-qwen", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()

    tgsphere = TGSphereArtifactBackend(
        args.tgsphere_artifact,
        allowed_root=args.tgsphere_allowed_root,
    )
    replay = D1ReplayBackend(args.d1_manifest, allowed_root=args.d1_allowed_root)
    mapping, mapping_sha256 = load_entity_mapping(args.reacr_mapping)
    reacr = REACRArtifactBackend(
        args.reacr_run_dir,
        allowed_root=args.reacr_allowed_root,
        entity_mapping=mapping,
        entity_mapping_sha256=mapping_sha256,
    )
    bridge, bridge_sha256 = load_dataset_bridge(
        args.dataset_bridge,
        allowed_root=args.dataset_bridge_allowed_root,
    )
    bridge.validate_datasets(
        tgsphere_dataset=tgsphere.dataset,
        reacr_dataset=reacr.dataset,
    )
    if replay.dataset != reacr.dataset:
        raise ValueError(
            f"D1 replay/REACR dataset mismatch: {replay.dataset!r} != {reacr.dataset!r}"
        )

    replay_references = dict(replay.case_references())
    reacr_references = dict(reacr.case_references())
    if replay_references != reacr_references:
        raise ValueError("D1 replay references do not exactly match the REACR artifact")
    unmapped: dict[int, list[str]] = {}
    for case_id, timestamp in reacr.case_references():
        result = reacr.predict(
            case_id=case_id,
            case_timestamp=timestamp,
            top_k=args.top_k,
        )
        missing = [item.native_entity for item in result.rankings if not item.mapped_service]
        if missing:
            unmapped[case_id] = missing
    if unmapped:
        raise ValueError(f"REACR Top-{args.top_k} contains unmapped entities: {unmapped}")

    tgsphere_case_references = {
        item.case_id: item.case_timestamp
        for sample_id in tgsphere.sample_ids()
        if (item := tgsphere.predict(sample_id)).case_id is not None
    }
    shared_ids = set(tgsphere_case_references) & set(reacr_references)
    timestamp_mismatches = sorted(
        case_id
        for case_id in shared_ids
        if tgsphere_case_references[case_id] != reacr_references[case_id]
    )
    if timestamp_mismatches:
        raise ValueError(
            "Shared cases have timestamp mismatches: " + str(timestamp_mismatches)
        )

    qwen_ok = None
    if args.check_qwen:
        qwen_ok = asyncio.run(qwen_health(Settings()))
        if not qwen_ok:
            raise RuntimeError("Configured local Qwen model is unavailable")
    report = {
        "schema_version": "system-contract-report/v1",
        "status": "pass",
        "execution_truth": {
            "tgsphere": "fixed_prediction_artifact_replay",
            "reacr": "fixed_prediction_artifact_replay",
            "qwen": "live_openai_compatible_service" if args.check_qwen else "not_checked",
        },
        "dataset_bridge": {
            "bridge_id": bridge.bridge_id,
            "sha256": bridge_sha256,
            "tgsphere_dataset": tgsphere.dataset,
            "reacr_dataset": reacr.dataset,
            "identity_keys": bridge.identity_keys,
        },
        "tgsphere": {
            "protocol_version": tgsphere.protocol_version,
            "split_seed": tgsphere.split_seed,
            "model_seed": tgsphere.random_seed,
            "test_prediction_count": len(tgsphere.sample_ids()),
            "case_prediction_count": len(tgsphere_case_references),
        },
        "reacr": {
            "case_count": len(reacr_references),
            "top_k_checked": args.top_k,
            "unmapped_entity_count": 0,
        },
        "alignment": {
            "shared_case_count": len(shared_ids),
            "timestamp_mismatch_count": 0,
            "replay_matches_reacr": True,
        },
        "qwen_health": qwen_ok,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
