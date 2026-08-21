"""Evaluation-only Qwen RCA ablation without algorithm inputs."""

from __future__ import annotations

import json

from qwen_agentic_aiops.agents.base import BaseAgent
from qwen_agentic_aiops.agents.hybrid_rca import ALLOWED_PLAYBOOKS
from qwen_agentic_aiops.llm.client import StructuredLLM
from qwen_agentic_aiops.llm.prompts import (
    QWEN_ONLY_RCA_PROMPT_VERSION,
    QWEN_ONLY_RCA_SYSTEM_PROMPT,
)
from qwen_agentic_aiops.llm.schemas import QwenRCADecision
from qwen_agentic_aiops.models.events import (
    AuditRecord,
    EvidenceKind,
    IncidentState,
    RCACandidate,
    RCAResult,
)
from qwen_agentic_aiops.tools.registry import ToolRegistry


class QwenOnlyRCAAgent(BaseAgent):
    """Rank roots from registered telemetry only; never read baseline or REACR."""

    def __init__(self, llm: StructuredLLM, tools: ToolRegistry) -> None:
        super().__init__("qwen-only-rca")
        if tools.has("get_baseline_rca") or tools.has("run_reacr"):
            raise ValueError("Qwen-only tools cannot include baseline RCA or REACR")
        self._llm = llm
        self._tools = tools

    async def process(self, state: IncidentState) -> IncidentState:
        if state.alert is None:
            return state
        await self._collect_registered_evidence(state)
        known_services = self._known_services(state)
        payload = {
            "incident_id": state.incident_id,
            "alert": state.alert.model_dump(mode="json"),
            "registered_evidence": [item.model_dump(mode="json") for item in state.evidence],
            "known_services": sorted(known_services),
            "allowed_playbooks": sorted(ALLOWED_PLAYBOOKS),
            "ablation_contract": {
                "algorithm_inputs": [],
                "forbidden_sources": ["deterministic-baseline", "reacr"],
            },
        }
        response = await self._llm.structured_complete(
            [
                {"role": "system", "content": QWEN_ONLY_RCA_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Rank root causes using telemetry evidence only:\n"
                    + json.dumps(payload),
                },
            ],
            QwenRCADecision,
        )
        self._validate_decision(state, response.value, known_services)
        selected_service = response.value.candidates[response.value.selected_index].service
        unique_candidates = []
        seen_services: set[str] = set()
        for item in response.value.candidates:
            if item.service not in seen_services:
                unique_candidates.append(item)
                seen_services.add(item.service)
        selected_index = next(
            index
            for index, item in enumerate(unique_candidates)
            if item.service == selected_service
        )
        result = RCAResult(
            source="qwen-only",
            model_version=response.model,
            candidates=[
                RCACandidate(
                    service=item.service,
                    cause_type=item.cause_type,
                    summary=item.summary,
                    score=item.confidence,
                    evidence_refs=item.evidence_refs,
                )
                for item in unique_candidates
            ],
            selected_index=selected_index,
            suggested_playbooks=response.value.suggested_playbooks,
            abstain=response.value.abstain,
            abstain_reason=response.value.abstain_reason,
        )
        state.hybrid_rca = result
        state.final_rca = None if result.abstain else result.model_copy(deep=True)
        state.audits.append(
            AuditRecord(
                actor=self.name,
                action="qwen_only_rca_decision",
                status="abstained" if result.abstain else "accepted",
                model=response.model,
                prompt_version=QWEN_ONLY_RCA_PROMPT_VERSION,
                latency_ms=response.latency_ms,
                detail=result.abstain_reason,
                metadata={
                    "algorithm_inputs": [],
                    "candidate_count": len(result.candidates),
                    "deduplicated_candidate_count": (
                        len(response.value.candidates) - len(result.candidates)
                    ),
                },
            )
        )
        return state

    async def _collect_registered_evidence(self, state: IncidentState) -> None:
        calls = [
            (
                "get_metric_evidence",
                {"service": state.alert.service, "metric": state.alert.metric},
            ),
            ("get_service_topology", {"service": state.alert.service}),
            ("list_recent_changes", {"service": state.alert.service, "limit": 10}),
        ]
        for name, arguments in calls:
            if self._tools.has(name):
                await self._tools.execute(name, arguments, state)

    @staticmethod
    def _known_services(state: IncidentState) -> set[str]:
        known = {state.alert.service} if state.alert else set()
        for evidence in state.evidence:
            if evidence.kind == EvidenceKind.TOPOLOGY:
                if evidence.service:
                    known.add(evidence.service)
                known.update(str(item) for item in evidence.payload.get("dependencies", []))
            if evidence.source == "d1-replay":
                for anomaly in evidence.payload.get("anomalies", []):
                    if isinstance(anomaly, dict) and anomaly.get("entity"):
                        known.add(str(anomaly["entity"]))
        return known

    @staticmethod
    def _validate_decision(
        state: IncidentState,
        decision: QwenRCADecision,
        known_services: set[str],
    ) -> None:
        available = state.evidence_ids()
        unknown_playbooks = set(decision.suggested_playbooks) - ALLOWED_PLAYBOOKS
        if unknown_playbooks:
            raise ValueError(
                "Qwen selected non-allowlisted playbooks: "
                + ", ".join(sorted(unknown_playbooks))
            )
        for candidate in decision.candidates:
            unknown_evidence = set(candidate.evidence_refs) - available
            if unknown_evidence:
                raise ValueError(
                    "Qwen referenced unregistered evidence: "
                    + ", ".join(sorted(unknown_evidence))
                )
            if candidate.service not in known_services:
                raise ValueError(f"Qwen referenced an unknown service: {candidate.service}")
