#!/usr/bin/env python3
"""Exercise the real local Qwen endpoint and shadow RCA workflow."""

from __future__ import annotations

import argparse
import asyncio
import json

from qwen_agentic_aiops.config import Settings
from qwen_agentic_aiops.factory import build_orchestrator
from qwen_agentic_aiops.llm.client import OpenAICompatibleClient
from qwen_agentic_aiops.models.events import (
    DatasetCaseContext,
    IncidentState,
    MetricObservation,
)


async def run(args: argparse.Namespace) -> None:
    reacr_enabled = args.reacr_run_dir is not None
    settings = Settings(
        agent_mode=args.mode,
        reacr_enabled=reacr_enabled,
        reacr_run_dir=args.reacr_run_dir,
        reacr_allowed_root=args.reacr_allowed_root,
        reacr_entity_mapping_path=args.reacr_mapping,
        reacr_top_k=args.reacr_top_k,
    )
    client = OpenAICompatibleClient(
        base_url=settings.qwen_base_url,
        api_key=settings.qwen_api_key,
        model=settings.qwen_model,
        timeout_seconds=settings.qwen_timeout_seconds,
        max_retries=settings.qwen_max_retries,
        temperature=settings.qwen_temperature,
    )
    assert await client.health(), "configured Qwen model was not discovered"

    result = await build_orchestrator(settings).run(
        IncidentState(
            observation=MetricObservation(
                service=args.service,
                metric="cpu_usage",
                value=92,
                threshold=70,
            ),
            dataset_context=(
                DatasetCaseContext(
                    dataset=args.dataset,
                    case_id=args.case_id,
                    case_timestamp=args.case_timestamp,
                )
                if reacr_enabled
                else None
            ),
        )
    )
    assert result.primary_rca is not None
    decision = result.shadow_rca if args.mode == "shadow" else result.hybrid_rca
    assert decision is not None, result.errors
    if args.mode == "shadow":
        assert result.final_rca is not None
        assert result.primary_rca.result_id == result.final_rca.result_id
        assert result.primary_rca.result_id != decision.result_id
    else:
        assert result.decision_trust_score is not None
        if result.final_rca is not None:
            assert result.final_rca.result_id == decision.result_id
    if reacr_enabled:
        reacr_evidence_ids = {
            item.evidence_id for item in result.evidence if item.source == "reacr"
        }
        assert reacr_evidence_ids, "REACR returned no registered evidence"
        assert reacr_evidence_ids.issubset(decision.selected.evidence_refs), (
            "the selected Qwen conclusion did not cite successful REACR evidence"
        )
        assert any(
            audit.actor == "tool:run_reacr" and audit.status == "success"
            for audit in result.audits
        )
        assert "label_nodes" not in result.model_dump_json()

    print(
        json.dumps(
            {
                "health": "ok",
                "mode": args.mode,
                "model": decision.model_version,
                "status": result.status,
                "primary": result.primary_rca.selected.model_dump(mode="json"),
                "qwen_decision": decision.selected.model_dump(mode="json"),
                "system_trust": result.decision_trust_score,
                "decision_accepted": result.final_rca is not None,
                "evidence_sources": [item.source for item in result.evidence],
                "reacr_tool_audits": [
                    audit.model_dump(mode="json")
                    for audit in result.audits
                    if audit.actor == "tool:run_reacr"
                ],
                "errors": result.errors,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["shadow", "hybrid"], default="shadow")
    parser.add_argument("--service", default="checkout-service")
    parser.add_argument("--reacr-run-dir")
    parser.add_argument("--reacr-allowed-root")
    parser.add_argument("--reacr-mapping")
    parser.add_argument("--reacr-top-k", type=int, default=5)
    parser.add_argument("--dataset", default="D1_raw_chain")
    parser.add_argument("--case-id", type=int)
    parser.add_argument("--case-timestamp", type=int)
    args = parser.parse_args()
    reacr_values = (
        args.reacr_run_dir,
        args.reacr_allowed_root,
        args.reacr_mapping,
        args.case_id,
        args.case_timestamp,
    )
    if any(value is not None for value in reacr_values) and not all(
        value is not None for value in reacr_values
    ):
        parser.error("all REACR artifact and case arguments must be provided together")
    if args.reacr_run_dir and args.mode != "hybrid":
        parser.error("REACR integration is available only in hybrid mode")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
