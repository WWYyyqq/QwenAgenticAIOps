"""Fail-safe Qwen root-cause analysis in non-authoritative shadow mode."""

from __future__ import annotations

import json

from qwen_agentic_aiops.agents.base import BaseAgent
from qwen_agentic_aiops.llm.client import StructuredLLM
from qwen_agentic_aiops.llm.prompts import RCA_PROMPT_VERSION, RCA_SYSTEM_PROMPT
from qwen_agentic_aiops.llm.schemas import QwenRCADecision
from qwen_agentic_aiops.models.events import (
    AuditRecord,
    IncidentState,
    RCACandidate,
    RCAResult,
)


class QwenShadowRCAAgent(BaseAgent):
    """Ask Qwen for an RCA opinion without changing the primary RCA."""

    def __init__(self, llm: StructuredLLM) -> None:
        super().__init__("qwen-shadow-rca")
        self._llm = llm

    async def process(self, state: IncidentState) -> IncidentState:
        if state.alert is None or state.primary_rca is None:
            return state

        payload = {
            "incident_id": state.incident_id,
            "alert": state.alert.model_dump(mode="json"),
            "registered_evidence": [item.model_dump(mode="json") for item in state.evidence],
            "primary_rca": state.primary_rca.model_dump(mode="json"),
            "known_services": [state.alert.service],
        }
        response = await self._llm.structured_complete(
            [
                {"role": "system", "content": RCA_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Analyze this incident payload:\n" + json.dumps(payload),
                },
            ],
            QwenRCADecision,
        )

        self._validate_grounding(state, response.value)
        state.shadow_rca = RCAResult(
            source="qwen-shadow",
            model_version=response.model,
            candidates=[
                RCACandidate(
                    service=item.service,
                    cause_type=item.cause_type,
                    summary=item.summary,
                    score=item.confidence,
                    evidence_refs=item.evidence_refs,
                )
                for item in response.value.candidates
            ],
            selected_index=response.value.selected_index,
            suggested_playbooks=response.value.suggested_playbooks,
            abstain=response.value.abstain,
            abstain_reason=response.value.abstain_reason,
        )
        state.audits.append(
            AuditRecord(
                actor=self.name,
                action="shadow_rca_decision",
                status="success",
                model=response.model,
                prompt_version=RCA_PROMPT_VERSION,
                latency_ms=response.latency_ms,
                metadata={
                    "primary_result_id": state.primary_rca.result_id,
                    "shadow_result_id": state.shadow_rca.result_id,
                    "selected_service": state.shadow_rca.selected.service,
                    "abstain": state.shadow_rca.abstain,
                },
            )
        )
        return state

    @staticmethod
    def _validate_grounding(state: IncidentState, decision: QwenRCADecision) -> None:
        evidence_ids = state.evidence_ids()
        known_services = {state.alert.service} if state.alert else set()
        for candidate in decision.candidates:
            unknown_evidence = set(candidate.evidence_refs) - evidence_ids
            if unknown_evidence:
                raise ValueError(
                    "Qwen referenced unregistered evidence: "
                    + ", ".join(sorted(unknown_evidence))
                )
            if candidate.service not in known_services:
                raise ValueError(f"Qwen referenced an unknown service: {candidate.service}")
