"""Deterministic trust scoring for a Qwen hybrid RCA recommendation."""

from __future__ import annotations

from datetime import timedelta

from pydantic import BaseModel, ConfigDict, Field

from qwen_agentic_aiops.models.events import IncidentState, RCAResult


class TrustBreakdown(BaseModel):
    """Explain every factor used by the system-computed trust score."""

    model_config = ConfigDict(extra="forbid")

    algorithm_agreement: float = Field(ge=0.0, le=1.0)
    evidence_coverage: float = Field(ge=0.0, le=1.0)
    temporal_consistency: float = Field(ge=0.0, le=1.0)
    topology_validity: float = Field(ge=0.0, le=1.0)
    historical_prior: float = Field(ge=0.0, le=1.0)
    total: float = Field(ge=0.0, le=1.0)


class HybridTrustPolicy:
    """Compute trust without using Qwen's self-reported confidence."""

    def __init__(self, *, historical_prior: float = 0.5) -> None:
        if not 0.0 <= historical_prior <= 1.0:
            raise ValueError("historical_prior must be between 0 and 1")
        self.historical_prior = historical_prior

    def evaluate(
        self,
        state: IncidentState,
        hybrid_result: RCAResult,
        known_services: set[str],
    ) -> TrustBreakdown:
        """Score agreement, evidence, time, topology, and prior deterministically."""

        selected = hybrid_result.selected
        algorithm_votes: list[str] = []
        if state.primary_rca:
            algorithm_votes.append(state.primary_rca.selected.service)
        for evidence in state.evidence:
            if evidence.source != "reacr" or evidence.kind.value != "algorithm":
                continue
            rankings = evidence.payload.get("rankings", [])
            if rankings and isinstance(rankings[0], dict):
                mapped_service = rankings[0].get("mapped_service")
                if mapped_service:
                    algorithm_votes.append(str(mapped_service))
        algorithm_agreement = (
            sum(vote == selected.service for vote in algorithm_votes) / len(algorithm_votes)
            if algorithm_votes
            else 0.0
        )

        cited = set(selected.evidence_refs)
        available = state.evidence_ids()
        denominator = max(min(len(available), 3), 1)
        evidence_coverage = min(len(cited & available) / denominator, 1.0)

        cited_evidence = [item for item in state.evidence if item.evidence_id in cited]
        if state.alert and cited_evidence:
            max_delta = timedelta(hours=1)
            temporal_consistency = sum(
                abs(item.observed_at - state.alert.occurred_at) <= max_delta
                for item in cited_evidence
            ) / len(cited_evidence)
        else:
            temporal_consistency = 0.0

        topology_validity = float(selected.service in known_services)
        total = (
            0.30 * algorithm_agreement
            + 0.25 * evidence_coverage
            + 0.20 * temporal_consistency
            + 0.15 * topology_validity
            + 0.10 * self.historical_prior
        )
        return TrustBreakdown(
            algorithm_agreement=algorithm_agreement,
            evidence_coverage=round(evidence_coverage, 4),
            temporal_consistency=round(temporal_consistency, 4),
            topology_validity=topology_validity,
            historical_prior=self.historical_prior,
            total=round(total, 4),
        )
