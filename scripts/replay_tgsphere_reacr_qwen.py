#!/usr/bin/env python3
"""Replay the label-free TGSphere -> REACR -> Qwen Hybrid pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from qwen_agentic_aiops.config import Settings
from qwen_agentic_aiops.datasets.d1_replay import D1ReplayBackend
from qwen_agentic_aiops.factory import build_orchestrator
from qwen_agentic_aiops.integrations.dataset_bridge import load_dataset_bridge
from qwen_agentic_aiops.integrations.tgsphere import TGSphereArtifactBackend
from qwen_agentic_aiops.llm.client import OpenAICompatibleClient
from qwen_agentic_aiops.models.events import Evidence, EvidenceKind
from qwen_agentic_aiops.models.pipeline import EndToEndPrediction, GateStatus, classify_gate


async def ensure_qwen_available(settings: Settings) -> None:
    client = OpenAICompatibleClient(
        base_url=settings.qwen_base_url,
        api_key=settings.qwen_api_key,
        model=settings.qwen_model,
        timeout_seconds=settings.qwen_timeout_seconds,
        max_retries=settings.qwen_max_retries,
        temperature=settings.qwen_temperature,
    )
    if not await client.health():
        raise RuntimeError(f"Qwen is unavailable at {settings.qwen_base_url}")


async def run(args: argparse.Namespace) -> None:
    tgsphere = TGSphereArtifactBackend(
        args.tgsphere_artifact,
        allowed_root=args.tgsphere_allowed_root,
    )
    replay = D1ReplayBackend(
        args.d1_manifest,
        allowed_root=args.d1_allowed_root,
        expected_dataset=args.d1_dataset,
    )
    replay_references = dict(replay.case_references())
    bridge, _ = load_dataset_bridge(
        args.dataset_bridge,
        allowed_root=args.dataset_bridge_allowed_root,
    )
    bridge.validate_datasets(
        tgsphere_dataset=tgsphere.dataset,
        reacr_dataset=replay.dataset,
    )
    settings = Settings(
        agent_mode="hybrid",
        reacr_enabled=True,
        reacr_run_dir=args.reacr_run_dir,
        reacr_allowed_root=args.reacr_allowed_root,
        reacr_entity_mapping_path=args.reacr_mapping,
        reacr_top_k=args.reacr_top_k,
    )
    await ensure_qwen_available(settings)
    orchestrator = build_orchestrator(settings)

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise ValueError(f"output exists; pass --overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("", encoding="utf-8")
    audit_output = Path(args.audit_output) if args.audit_output else None
    if audit_output is not None:
        audit_output.parent.mkdir(parents=True, exist_ok=True)
        audit_output.write_text("", encoding="utf-8")

    counts = {status.value: 0 for status in GateStatus}
    sample_ids = tgsphere.sample_ids()
    if args.sample_id:
        requested = set(args.sample_id)
        unknown = requested - set(sample_ids)
        if unknown:
            raise ValueError(f"requested TGSphere samples are absent: {sorted(unknown)}")
        sample_ids = [sample_id for sample_id in sample_ids if sample_id in requested]
    for sample_id in sample_ids:
        anomaly = tgsphere.predict(sample_id)
        status = classify_gate(
            detected=anomaly.detected,
            case_id=anomaly.case_id,
            case_timestamp=anomaly.case_timestamp,
            replay_references=replay_references,
        )
        ranking: list[str] = []
        abstain = False
        rca_latency_ms = None
        state = None
        if status == GateStatus.RCA_READY:
            assert anomaly.case_id is not None and anomaly.case_timestamp is not None
            state = replay.incident_state(
                case_id=anomaly.case_id,
                case_timestamp=anomaly.case_timestamp,
            )
            state.evidence.append(
                Evidence(
                    kind=EvidenceKind.ALGORITHM,
                    source="tgsphere",
                    service=state.observation.service,
                    summary=(
                        f"TGSphere detected anomaly score {anomaly.score:.6g} "
                        f"for window {anomaly.sample_id}"
                    ),
                    observed_at=state.observation.timestamp,
                    payload=anomaly.model_dump(mode="json"),
                )
            )
            started = perf_counter()
            try:
                state = await orchestrator.run(state)
                rca_latency_ms = (perf_counter() - started) * 1000
                decision = state.final_rca
                if decision is None:
                    status = GateStatus.RCA_ABSTAINED
                    abstain = True
                else:
                    status = GateStatus.RCA_COMPLETED
                    ranking = [item.service for item in decision.candidates]
                    abstain = decision.abstain
            except Exception as exc:
                rca_latency_ms = (perf_counter() - started) * 1000
                status = GateStatus.RCA_FAILED
                if audit_output is not None:
                    with audit_output.open("a", encoding="utf-8") as handle:
                        handle.write(
                            json.dumps(
                                {
                                    "sample_id": sample_id,
                                    "case_id": anomaly.case_id,
                                    "status": status.value,
                                    "error": f"{type(exc).__name__}: {exc}",
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
        item = EndToEndPrediction(
            sample_id=sample_id,
            anomaly_score=anomaly.score,
            anomaly_detected=anomaly.detected,
            detected_at=anomaly.window_end,
            case_id=anomaly.case_id,
            case_timestamp=anomaly.case_timestamp,
            gate_status=status,
            ranked_entities=ranking,
            rca_abstain=abstain,
            anomaly_runtime_ms=anomaly.runtime_ms,
            rca_latency_ms=rca_latency_ms,
        )
        with output.open("a", encoding="utf-8") as handle:
            handle.write(item.model_dump_json() + "\n")
        if state is not None and audit_output is not None:
            with audit_output.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "sample_id": sample_id,
                            "case_id": anomaly.case_id,
                            "status": status.value,
                            "incident_status": state.status,
                            "evidence_sources": [value.source for value in state.evidence],
                            "trust": state.decision_trust_score,
                            "errors": state.errors,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
        counts[status.value] += 1
        if status not in {GateStatus.NOT_TRIGGERED, GateStatus.TRIGGER_WITHOUT_CASE}:
            print(
                f"sample={sample_id} gate={status.value} "
                f"top1={ranking[0] if ranking else '-'}",
                flush=True,
            )
    print(json.dumps(counts, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tgsphere-artifact", required=True)
    parser.add_argument("--tgsphere-allowed-root", required=True)
    parser.add_argument("--d1-manifest", required=True)
    parser.add_argument("--d1-allowed-root", required=True)
    parser.add_argument("--d1-dataset", default="D1_raw_chain")
    parser.add_argument(
        "--dataset-bridge",
        default="configs/dataset-bridges/aiops-d1.json",
    )
    parser.add_argument("--dataset-bridge-allowed-root", default="configs")
    parser.add_argument("--reacr-run-dir", required=True)
    parser.add_argument("--reacr-allowed-root", required=True)
    parser.add_argument("--reacr-mapping", required=True)
    parser.add_argument("--reacr-top-k", type=int, default=5)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit-output")
    parser.add_argument("--sample-id", action="append")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
