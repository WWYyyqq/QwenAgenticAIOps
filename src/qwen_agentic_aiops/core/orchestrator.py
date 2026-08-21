"""Explicit, fail-safe incident workflow orchestration."""

from __future__ import annotations

from qwen_agentic_aiops.agents.base import BaseAgent
from qwen_agentic_aiops.models.events import IncidentState


class Orchestrator:
    """Run the deterministic primary path and an optional shadow RCA path."""

    def __init__(
        self,
        *,
        monitor: BaseAgent,
        primary_rca: BaseAgent | None,
        shadow_rca: BaseAgent | None = None,
        hybrid_rca: BaseAgent | None = None,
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

    async def run(self, state: IncidentState) -> IncidentState:
        """Process one observation with deterministic authority."""

        state = await self.monitor.handle(state)
        if state.alert is None:
            return state

        if self.primary_rca is not None:
            state = await self.primary_rca.handle(state)
            if state.primary_rca is None:
                state.status = "needs_human_review"
                return state
            state.final_rca = state.primary_rca.model_copy(deep=True)

        if self.shadow_rca is not None:
            assert state.primary_rca is not None and state.final_rca is not None
            primary_result_id = state.primary_rca.result_id
            final_result_id = state.final_rca.result_id
            state = await self.shadow_rca.handle(state)
            if state.primary_rca is None or state.primary_rca.result_id != primary_result_id:
                raise RuntimeError("A shadow agent modified the authoritative primary RCA")
            if state.final_rca is None or state.final_rca.result_id != final_result_id:
                raise RuntimeError("A shadow agent modified the final RCA")

        if self.hybrid_rca is not None:
            state.final_rca = None
            state = await self.hybrid_rca.handle(state)
            if state.final_rca is None:
                state.status = "needs_human_review"
                return state

        state.status = "rca_completed"
        return state
