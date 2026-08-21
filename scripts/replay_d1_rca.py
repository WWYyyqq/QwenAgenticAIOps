#!/usr/bin/env python3
"""Replay label-free D1 cases through baseline or REACR + Qwen hybrid RCA."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from qwen_agentic_aiops.config import Settings
from qwen_agentic_aiops.datasets.d1_replay import D1ReplayBackend
from qwen_agentic_aiops.evaluation.rca import (
    RCAPrediction,
    load_prediction_jsonl,
)
from qwen_agentic_aiops.factory import build_orchestrator
from qwen_agentic_aiops.llm.client import OpenAICompatibleClient


def append_prediction(path: Path, prediction: RCAPrediction) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(prediction.model_dump_json() + "\n")
        handle.flush()


def append_audit(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()


def existing_case_ids(path: Path, *, resume: bool, overwrite: bool) -> set[int]:
    if not path.exists():
        return set()
    if overwrite:
        path.write_text("", encoding="utf-8")
        return set()
    if not resume:
        raise ValueError(f"output already exists; use --resume or --overwrite: {path}")
    return {item.case_id for item in load_prediction_jsonl(path)}


def build_settings(args: argparse.Namespace) -> Settings:
    if args.mode == "baseline":
        return Settings(agent_mode="baseline")
    if args.mode == "qwen_only":
        return Settings(agent_mode="qwen_only")
    return Settings(
        agent_mode="hybrid",
        reacr_enabled=True,
        reacr_run_dir=args.reacr_run_dir,
        reacr_allowed_root=args.reacr_allowed_root,
        reacr_entity_mapping_path=args.reacr_mapping,
        reacr_top_k=args.reacr_top_k,
    )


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
        raise RuntimeError(
            f"Qwen model {settings.qwen_model!r} was not discovered at "
            f"{settings.qwen_base_url}"
        )


async def run(args: argparse.Namespace) -> None:
    replay = D1ReplayBackend(
        args.manifest,
        allowed_root=args.manifest_allowed_root,
        expected_dataset=args.dataset,
    )
    settings = build_settings(args)
    if args.mode in {"hybrid", "qwen_only"}:
        await ensure_qwen_available(settings)
    orchestrator = build_orchestrator(settings)

    output = Path(args.output)
    completed = existing_case_ids(
        output,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    audit_output = Path(args.audit_output) if args.audit_output else None
    if audit_output is not None:
        if args.overwrite:
            audit_output.parent.mkdir(parents=True, exist_ok=True)
            audit_output.write_text("", encoding="utf-8")
        elif audit_output.exists() and not args.resume:
            raise ValueError(
                f"audit output already exists; use --resume or --overwrite: {audit_output}"
            )
    selected_ids = set(args.case_id or [])
    references = [
        reference
        for reference in replay.case_references()
        if not selected_ids or reference[0] in selected_ids
    ]
    if selected_ids - {case_id for case_id, _ in references}:
        unknown = sorted(selected_ids - {case_id for case_id, _ in references})
        raise ValueError(f"requested cases are absent from the manifest: {unknown}")
    if args.limit is not None:
        references = references[: args.limit]

    written = 0
    for case_id, case_timestamp in references:
        if case_id in completed:
            continue
        state = replay.incident_state(
            case_id=case_id,
            case_timestamp=case_timestamp,
        )
        started = perf_counter()
        result = await orchestrator.run(state)
        latency_ms = (perf_counter() - started) * 1000
        serialized = result.model_dump_json()
        if "label_nodes" in serialized or "positive_entities" in serialized:
            raise RuntimeError("evaluation labels crossed into the runtime incident state")

        decision = result.final_rca
        prediction = RCAPrediction(
            case_id=case_id,
            ranked_entities=(
                [item.service for item in decision.candidates] if decision else []
            ),
            abstain=decision is None or decision.abstain,
            latency_ms=latency_ms,
        )
        append_prediction(output, prediction)
        if audit_output is not None:
            hybrid_decision = result.hybrid_rca
            audited_decision = hybrid_decision or result.primary_rca
            reacr_evidence_ids = {
                item.evidence_id for item in result.evidence if item.source == "reacr"
            }
            selected_evidence_refs = (
                set(audited_decision.selected.evidence_refs)
                if audited_decision is not None
                else set()
            )
            append_audit(
                audit_output,
                {
                    "schema_version": "d1-rca-audit/v1",
                    "case_id": case_id,
                    "case_timestamp": case_timestamp,
                    "mode": args.mode,
                    "status": result.status,
                    "primary_top1": (
                        result.primary_rca.selected.service if result.primary_rca else None
                    ),
                    "decision_source": (
                        audited_decision.source if audited_decision else None
                    ),
                    "decision_model": (
                        audited_decision.model_version if audited_decision else None
                    ),
                    "decision_top1": (
                        audited_decision.selected.service if audited_decision else None
                    ),
                    "decision_accepted": result.final_rca is not None,
                    "abstain": prediction.abstain,
                    "system_trust": result.decision_trust_score,
                    "trust_factors": result.decision_trust_factors,
                    "evidence_sources": [item.source for item in result.evidence],
                    "reacr_evidence_count": len(reacr_evidence_ids),
                    "selected_cites_all_reacr": reacr_evidence_ids.issubset(
                        selected_evidence_refs
                    ),
                    "mandatory_citation_retries": [
                        audit.status
                        for audit in result.audits
                        if audit.action == "mandatory_citation_retry"
                    ],
                    "latency_ms": latency_ms,
                    "errors": result.errors,
                },
            )
        written += 1
        print(
            f"case={case_id} mode={args.mode} status={result.status} "
            f"top1={prediction.ranked_entities[0] if prediction.ranked_entities else '-'} "
            f"abstain={prediction.abstain} latency_ms={latency_ms:.1f}",
            flush=True,
        )
    print(
        f"wrote {written} {args.mode} predictions; "
        f"{len(completed)} existing cases were preserved in {output}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["baseline", "qwen_only", "hybrid"], required=True
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-allowed-root", required=True)
    parser.add_argument("--dataset", default="D1_raw_chain")
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit-output")
    parser.add_argument("--case-id", type=int, action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reacr-run-dir")
    parser.add_argument("--reacr-allowed-root")
    parser.add_argument("--reacr-mapping")
    parser.add_argument("--reacr-top-k", type=int, default=5)
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    reacr_values = (
        args.reacr_run_dir,
        args.reacr_allowed_root,
        args.reacr_mapping,
    )
    if args.mode == "hybrid" and not all(reacr_values):
        parser.error("hybrid mode requires all REACR artifact arguments")
    if args.mode != "hybrid" and any(reacr_values):
        parser.error("REACR artifact arguments are valid only in hybrid mode")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
