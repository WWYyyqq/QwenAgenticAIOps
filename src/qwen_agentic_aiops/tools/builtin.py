"""Built-in read-only evidence tools for the initial tool registry."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from qwen_agentic_aiops.models.events import Evidence, EvidenceKind, IncidentState
from qwen_agentic_aiops.tools.registry import EvidenceTool


class MetricEvidenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: str = Field(min_length=1)
    metric: str = Field(min_length=1)


class MetricEvidenceTool(EvidenceTool):
    """Read metric evidence already registered on this incident."""

    name = "get_metric_evidence"
    description = "Return registered metric evidence for one known service and metric."
    input_model = MetricEvidenceInput

    async def run(
        self,
        arguments: MetricEvidenceInput,
        state: IncidentState,
    ) -> list[Evidence]:
        return [
            item
            for item in state.evidence
            if item.kind == EvidenceKind.METRIC
            and item.service == arguments.service
            and item.payload.get("metric") == arguments.metric
        ]


class BaselineRCAInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1)


class BaselineRCATool(EvidenceTool):
    """Expose the deterministic primary RCA as versioned algorithm evidence."""

    name = "get_baseline_rca"
    description = "Return the deterministic primary RCA result for this incident."
    input_model = BaselineRCAInput

    async def run(
        self,
        arguments: BaselineRCAInput,
        state: IncidentState,
    ) -> list[Evidence]:
        if arguments.incident_id != state.incident_id or state.primary_rca is None:
            return []
        selected = state.primary_rca.selected
        return [
            Evidence(
                kind=EvidenceKind.ALGORITHM,
                source=state.primary_rca.source,
                service=selected.service,
                summary=(
                    f"Primary RCA selected {selected.service}: "
                    f"{selected.cause_type} (score={selected.score:.3f})"
                ),
                payload={
                    "algorithm_result_id": state.primary_rca.result_id,
                    "model_version": state.primary_rca.model_version,
                    "selected": selected.model_dump(mode="json"),
                    "suggested_playbooks": state.primary_rca.suggested_playbooks,
                },
            )
        ]


class ServiceTopologyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: str = Field(min_length=1)


class ServiceTopologyTool(EvidenceTool):
    """Read a supplied service dependency catalog; never query arbitrary hosts."""

    name = "get_service_topology"
    description = "Return known direct dependencies for one catalogued service."
    input_model = ServiceTopologyInput

    def __init__(self, topology: dict[str, list[str]]) -> None:
        self._topology = {service: list(dependencies) for service, dependencies in topology.items()}

    async def run(
        self,
        arguments: ServiceTopologyInput,
        state: IncidentState,
    ) -> list[Evidence]:
        del state
        if arguments.service not in self._topology:
            return []
        dependencies = self._topology[arguments.service]
        return [
            Evidence(
                kind=EvidenceKind.TOPOLOGY,
                source="service-catalog",
                service=arguments.service,
                summary=(
                    f"{arguments.service} directly depends on: "
                    + (", ".join(dependencies) if dependencies else "none")
                ),
                payload={"dependencies": dependencies},
            )
        ]


class RecentChangesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=50)


class RecentChangesTool(EvidenceTool):
    """Read injected change summaries from a bounded in-memory catalog."""

    name = "list_recent_changes"
    description = "Return recent registered changes for one catalogued service."
    input_model = RecentChangesInput

    def __init__(self, changes: dict[str, list[str]]) -> None:
        self._changes = {service: list(items) for service, items in changes.items()}

    async def run(
        self,
        arguments: RecentChangesInput,
        state: IncidentState,
    ) -> list[Evidence]:
        del state
        return [
            Evidence(
                kind=EvidenceKind.CHANGE,
                source="change-catalog",
                service=arguments.service,
                summary=change,
                payload={"change": change},
            )
            for change in self._changes.get(arguments.service, [])[: arguments.limit]
        ]
