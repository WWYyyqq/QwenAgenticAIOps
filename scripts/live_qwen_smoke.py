#!/usr/bin/env python3
"""Exercise the real local Qwen endpoint and shadow RCA workflow."""

from __future__ import annotations

import argparse
import asyncio
import json

from qwen_agentic_aiops.config import Settings
from qwen_agentic_aiops.factory import build_orchestrator
from qwen_agentic_aiops.llm.client import OpenAICompatibleClient
from qwen_agentic_aiops.models.events import IncidentState, MetricObservation


async def run(mode: str) -> None:
    settings = Settings(agent_mode=mode)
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
                service="checkout-service",
                metric="cpu_usage",
                value=92,
                threshold=70,
            )
        )
    )
    assert result.primary_rca is not None
    assert result.final_rca is not None
    decision = result.shadow_rca if mode == "shadow" else result.hybrid_rca
    assert decision is not None, result.errors
    if mode == "shadow":
        assert result.primary_rca.result_id == result.final_rca.result_id
        assert result.primary_rca.result_id != decision.result_id
    else:
        assert result.decision_trust_score is not None
        if result.final_rca is not None:
            assert result.final_rca.result_id == decision.result_id

    print(
        json.dumps(
            {
                "health": "ok",
                "mode": mode,
                "model": decision.model_version,
                "status": result.status,
                "primary": result.primary_rca.selected.model_dump(mode="json"),
                "qwen_decision": decision.selected.model_dump(mode="json"),
                "system_trust": result.decision_trust_score,
                "decision_accepted": result.final_rca is not None,
                "errors": result.errors,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["shadow", "hybrid"], default="shadow")
    args = parser.parse_args()
    asyncio.run(run(args.mode))


if __name__ == "__main__":
    main()
