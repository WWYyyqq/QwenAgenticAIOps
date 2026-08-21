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
        primary_rca: BaseAgent,
        shadow_rca: BaseAgent | None = None,
    ) -> None:
        self.monitor = monitor
        self.primary_rca = primary_rca
        self.shadow_rca = shadow_rca

    async def run(self, state: IncidentState) -> IncidentState:
        """Process one observation with deterministic authority."""

        state = await self.monitor.handle(state)
        if state.alert is None:
            return state

        state = await self.primary_rca.handle(state)
        if state.primary_rca is None:
            state.status = "needs_human_review"
            return state

        if self.shadow_rca is not None:
            primary_result_id = state.primary_rca.result_id
            state = await self.shadow_rca.handle(state)
            if state.primary_rca is None or state.primary_rca.result_id != primary_result_id:
                raise RuntimeError("A shadow agent modified the authoritative primary RCA")

        state.status = "rca_completed"
        return state
