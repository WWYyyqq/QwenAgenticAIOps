"""Shared incident workflow interface."""

from typing import Protocol

from qwen_agentic_aiops.models.events import IncidentState


class IncidentWorkflow(Protocol):
    """A runtime capable of processing one incident state."""

    async def run(self, state: IncidentState) -> IncidentState:
        """Run one incident to a terminal workflow state."""
