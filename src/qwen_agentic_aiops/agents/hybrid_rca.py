"""Hybrid RCA: collect algorithm evidence, ask Qwen, then apply policy."""

from __future__ import annotations

import json

from qwen_agentic_aiops.agents.base import BaseAgent
from qwen_agentic_aiops.llm.client import StructuredLLM, StructuredResponse
from qwen_agentic_aiops.llm.prompts import (
    HYBRID_RCA_PROMPT_VERSION,
    HYBRID_RCA_SYSTEM_PROMPT,
)
from qwen_agentic_aiops.llm.schemas import QwenRCADecision
from qwen_agentic_aiops.models.events import (
    AuditRecord,
    EvidenceKind,
    IncidentState,
    RCACandidate,
    RCAResult,
)
from qwen_agentic_aiops.policies.hybrid_trust import HybridTrustPolicy
from qwen_agentic_aiops.tools.registry import ToolRegistry

ALLOWED_PLAYBOOKS = {
    "restart_pod",
    "scale_up",
    "rate_limit",
    "circuit_breaker",
    "rollback",
    "rollback_config",
    "heap_dump",
}


class HybridRCAAgent(BaseAgent):
    """Produce a grounded Qwen recommendation guarded by deterministic trust."""

    def __init__(
        self,
        llm: StructuredLLM,
        tools: ToolRegistry,
        *,
        trust_threshold: float = 0.6,
        trust_policy: HybridTrustPolicy | None = None,
        reacr_top_k: int = 5,
    ) -> None:
        super().__init__("hybrid-rca")
        if not 0.0 <= trust_threshold <= 1.0:
            raise ValueError("trust_threshold must be between 0 and 1")
        self._llm = llm
        self._tools = tools
        self._trust_threshold = trust_threshold
        self._trust_policy = trust_policy or HybridTrustPolicy()
        if not 1 <= reacr_top_k <= 100:
            raise ValueError("reacr_top_k must be between 1 and 100")
        self._reacr_top_k = reacr_top_k

    async def process(self, state: IncidentState) -> IncidentState:
        if state.alert is None or state.primary_rca is None:
            return state

        await self._collect_registered_evidence(state)
        known_services = self._known_services(state)
        required_evidence_ids = [
            item.evidence_id for item in state.evidence if item.source == "reacr"
        ]
        payload = {
            "incident_id": state.incident_id,
            "alert": state.alert.model_dump(mode="json"),
            "registered_evidence": [item.model_dump(mode="json") for item in state.evidence],
            "primary_rca": state.primary_rca.model_dump(mode="json"),
            "dataset_context": (
                state.dataset_context.model_dump(mode="json")
                if state.dataset_context
                else None
            ),
            "known_services": sorted(known_services),
            "allowed_playbooks": sorted(ALLOWED_PLAYBOOKS),
            "required_evidence_ids": required_evidence_ids,
            "citation_contract": {
                "selected_candidate_must_include": required_evidence_ids,
                "alternative": "set abstain=true with abstain_reason",
            },
        }
        messages = [
            {"role": "system", "content": HYBRID_RCA_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Fuse the registered incident evidence. Before selecting a candidate, "
                    "copy citation_contract.selected_candidate_must_include into that "
                    "candidate's evidence_refs:\n"
                    + json.dumps(payload)
                ),
            },
        ]
        response = await self._llm.structured_complete(
            messages,
            QwenRCADecision,
        )
        missing_required = self._missing_required_evidence(
            response.value,
            required_evidence_ids,
        )
        if missing_required:
            first_response = response
            retry = await self._llm.structured_complete(
                messages
                + [
                    {
                        "role": "assistant",
                        "content": first_response.value.model_dump_json(),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Your selected candidate violated the mandatory citation "
                            "contract. Regenerate the complete JSON response. If abstain=false, "
                            "the selected candidate evidence_refs MUST include these exact IDs: "
                            + json.dumps(missing_required)
                            + ". Otherwise set abstain=true with an abstain_reason."
                        ),
                    },
                ],
                QwenRCADecision,
            )
            response = StructuredResponse(
                value=retry.value,
                model=retry.model,
                latency_ms=first_response.latency_ms + retry.latency_ms,
            )
            state.audits.append(
                AuditRecord(
                    actor=self.name,
                    action="mandatory_citation_retry",
                    status=(
                        "corrected"
                        if not self._missing_required_evidence(
                            response.value,
                            required_evidence_ids,
                        )
                        else "failed"
                    ),
                    model=response.model,
                    prompt_version=HYBRID_RCA_PROMPT_VERSION,
                    latency_ms=response.latency_ms,
                    metadata={"missing_evidence_ids": missing_required},
                )
            )
        self._validate_decision(
            state,
            response.value,
            known_services,
            required_evidence_ids,
        )

        result = RCAResult(
            source="qwen-hybrid",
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
        trust = self._trust_policy.evaluate(state, result, known_services)
        state.decision_trust_score = trust.total
        state.decision_trust_factors = trust.model_dump()

        if result.abstain or trust.total < self._trust_threshold:
            result.abstain = True
            result.abstain_reason = result.abstain_reason or (
                f"System trust {trust.total:.3f} is below threshold "
                f"{self._trust_threshold:.3f}"
            )
            state.final_rca = None
        else:
            state.final_rca = result.model_copy(deep=True)
        state.hybrid_rca = result
        state.audits.append(
            AuditRecord(
                actor=self.name,
                action="hybrid_rca_decision",
                status="abstained" if result.abstain else "accepted",
                model=response.model,
                prompt_version=HYBRID_RCA_PROMPT_VERSION,
                latency_ms=response.latency_ms,
                detail=result.abstain_reason,
                metadata={
                    "hybrid_result_id": result.result_id,
                    "system_trust": trust.total,
                    "trust_factors": trust.model_dump(),
                },
            )
        )
        return state

    @staticmethod
    def _missing_required_evidence(
        decision: QwenRCADecision,
        required_evidence_ids: list[str],
    ) -> list[str]:
        if decision.abstain:
            return []
        selected_refs = set(decision.candidates[decision.selected_index].evidence_refs)
        return [item for item in required_evidence_ids if item not in selected_refs]

    async def _collect_registered_evidence(self, state: IncidentState) -> None:
        calls = [
            (
                "get_metric_evidence",
                {"service": state.alert.service, "metric": state.alert.metric},
            ),
            ("get_baseline_rca", {"incident_id": state.incident_id}),
            ("get_service_topology", {"service": state.alert.service}),
            ("list_recent_changes", {"service": state.alert.service, "limit": 10}),
        ]
        if state.dataset_context and self._tools.has("run_reacr"):
            calls.append(
                (
                    "run_reacr",
                    {
                        "dataset": state.dataset_context.dataset,
                        "case_id": state.dataset_context.case_id,
                        "case_timestamp": state.dataset_context.case_timestamp,
                        "top_k": self._reacr_top_k,
                    },
                )
            )
        for name, arguments in calls:
            if self._tools.has(name):
                await self._tools.execute(name, arguments, state)

    @staticmethod
    def _known_services(state: IncidentState) -> set[str]:
        known = {state.alert.service} if state.alert else set()
        for item in state.evidence:
            if item.kind == EvidenceKind.TOPOLOGY:
                known.update(str(value) for value in item.payload.get("dependencies", []))
                if item.service:
                    known.add(item.service)
            if item.kind == EvidenceKind.ALGORITHM and item.source == "reacr":
                for ranking in item.payload.get("rankings", []):
                    if isinstance(ranking, dict) and ranking.get("mapped_service"):
                        known.add(str(ranking["mapped_service"]))
        return known

    @staticmethod
    def _validate_decision(
        state: IncidentState,
        decision: QwenRCADecision,
        known_services: set[str],
        required_evidence_ids: list[str],
    ) -> None:
        available = state.evidence_ids()
        unknown_playbooks = set(decision.suggested_playbooks) - ALLOWED_PLAYBOOKS
        if unknown_playbooks:
            raise ValueError(
                "Qwen selected non-allowlisted playbooks: "
                + ", ".join(sorted(unknown_playbooks))
            )
        selected = decision.candidates[decision.selected_index]
        missing_required = set(required_evidence_ids) - set(selected.evidence_refs)
        if missing_required and not decision.abstain:
            raise ValueError(
                "Qwen selected a conclusion without required algorithm evidence: "
                + ", ".join(sorted(missing_required))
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
