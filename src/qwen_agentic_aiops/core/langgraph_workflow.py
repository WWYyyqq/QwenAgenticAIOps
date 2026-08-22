"""LangGraph runtime preserving the native orchestrator's safety semantics."""

from __future__ import annotations

from typing import Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from qwen_agentic_aiops.agents.base import BaseAgent
from qwen_agentic_aiops.models.events import IncidentState


class AIOpsGraphState(TypedDict):
    """Small graph envelope; the domain state remains a strict Pydantic model."""

    incident: IncidentState


MonitorRoute = Literal["end", "primary_rca", "hybrid_rca"]
PrimaryRoute = Literal["human_review", "shadow_rca", "hybrid_rca", "finalize"]
HybridRoute = Literal["human_review", "finalize"]


class LangGraphOrchestrator:
    """Execute the existing agents as explicit LangGraph nodes and conditional edges."""

    def __init__(
        self,
        *,
        monitor: BaseAgent,
        primary_rca: BaseAgent | None,
        shadow_rca: BaseAgent | None = None,
        hybrid_rca: BaseAgent | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        if shadow_rca is not None and hybrid_rca is not None:
            raise ValueError("shadow_rca and hybrid_rca modes are mutually exclusive")
        if primary_rca is None and hybrid_rca is None:
            raise ValueError("a workflow without primary RCA requires a hybrid agent")
        if primary_rca is None and shadow_rca is not None:
            raise ValueError("shadow RCA requires an authoritative primary RCA")

        self.monitor = monitor
        self.primary_rca = primary_rca
        self.shadow_rca = shadow_rca
        self.hybrid_rca = hybrid_rca
        self.checkpointer = checkpointer
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AIOpsGraphState)
        builder.add_node("monitor", self._monitor_node)
        builder.add_node("human_review", self._human_review_node)
        builder.add_node("finalize", self._finalize_node)
        builder.add_edge(START, "monitor")

        monitor_paths: dict[MonitorRoute, str] = {"end": END}
        if self.primary_rca is not None:
            builder.add_node("primary_rca", self._primary_node)
            monitor_paths["primary_rca"] = "primary_rca"
        if self.hybrid_rca is not None:
            builder.add_node("hybrid_rca", self._hybrid_node)
            if self.primary_rca is None:
                monitor_paths["hybrid_rca"] = "hybrid_rca"
        builder.add_conditional_edges("monitor", self._route_after_monitor, monitor_paths)

        if self.primary_rca is not None:
            primary_paths: dict[PrimaryRoute, str] = {"human_review": "human_review"}
            if self.shadow_rca is not None:
                builder.add_node("shadow_rca", self._shadow_node)
                primary_paths["shadow_rca"] = "shadow_rca"
                builder.add_edge("shadow_rca", "finalize")
            elif self.hybrid_rca is not None:
                primary_paths["hybrid_rca"] = "hybrid_rca"
            else:
                primary_paths["finalize"] = "finalize"
            builder.add_conditional_edges(
                "primary_rca",
                self._route_after_primary,
                primary_paths,
            )

        if self.hybrid_rca is not None:
            builder.add_conditional_edges(
                "hybrid_rca",
                self._route_after_hybrid,
                {"human_review": "human_review", "finalize": "finalize"},
            )

        builder.add_edge("human_review", END)
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=self.checkpointer)

    async def run(self, state: IncidentState) -> IncidentState:
        """Run one incident with an incident-scoped LangGraph thread."""

        config = None
        if self.checkpointer is not None:
            config = {"configurable": {"thread_id": state.incident_id}}
        result = await self.graph.ainvoke({"incident": state}, config=config)
        return result["incident"]

    async def _monitor_node(self, graph_state: AIOpsGraphState) -> AIOpsGraphState:
        return {"incident": await self.monitor.handle(graph_state["incident"])}

    async def _primary_node(self, graph_state: AIOpsGraphState) -> AIOpsGraphState:
        assert self.primary_rca is not None
        incident = await self.primary_rca.handle(graph_state["incident"])
        if incident.primary_rca is None:
            incident.status = "needs_human_review"
        else:
            incident.final_rca = incident.primary_rca.model_copy(deep=True)
        return {"incident": incident}

    async def _shadow_node(self, graph_state: AIOpsGraphState) -> AIOpsGraphState:
        assert self.shadow_rca is not None
        incident = graph_state["incident"]
        assert incident.primary_rca is not None and incident.final_rca is not None
        primary_result_id = incident.primary_rca.result_id
        final_result_id = incident.final_rca.result_id
        incident = await self.shadow_rca.handle(incident)
        if incident.primary_rca is None or incident.primary_rca.result_id != primary_result_id:
            raise RuntimeError("A shadow agent modified the authoritative primary RCA")
        if incident.final_rca is None or incident.final_rca.result_id != final_result_id:
            raise RuntimeError("A shadow agent modified the final RCA")
        return {"incident": incident}

    async def _hybrid_node(self, graph_state: AIOpsGraphState) -> AIOpsGraphState:
        assert self.hybrid_rca is not None
        incident = graph_state["incident"]
        incident.final_rca = None
        incident = await self.hybrid_rca.handle(incident)
        if incident.final_rca is None:
            incident.status = "needs_human_review"
        return {"incident": incident}

    @staticmethod
    async def _human_review_node(graph_state: AIOpsGraphState) -> AIOpsGraphState:
        incident = graph_state["incident"]
        incident.status = "needs_human_review"
        return {"incident": incident}

    @staticmethod
    async def _finalize_node(graph_state: AIOpsGraphState) -> AIOpsGraphState:
        incident = graph_state["incident"]
        incident.status = "rca_completed"
        return {"incident": incident}

    async def _route_after_monitor(self, graph_state: AIOpsGraphState) -> MonitorRoute:
        if graph_state["incident"].alert is None:
            return "end"
        return "primary_rca" if self.primary_rca is not None else "hybrid_rca"

    async def _route_after_primary(self, graph_state: AIOpsGraphState) -> PrimaryRoute:
        if graph_state["incident"].primary_rca is None:
            return "human_review"
        if self.shadow_rca is not None:
            return "shadow_rca"
        if self.hybrid_rca is not None:
            return "hybrid_rca"
        return "finalize"

    @staticmethod
    async def _route_after_hybrid(graph_state: AIOpsGraphState) -> HybridRoute:
        return (
            "finalize"
            if graph_state["incident"].final_rca is not None
            else "human_review"
        )
