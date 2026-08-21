"""Common agent lifecycle."""

from __future__ import annotations

from abc import ABC, abstractmethod
from time import perf_counter

from qwen_agentic_aiops.models.events import AuditRecord, IncidentState, utc_now


class BaseAgent(ABC):
    """Execute one state transition and record deterministic audit metadata."""

    def __init__(self, name: str) -> None:
        self.name = name

    async def handle(self, state: IncidentState) -> IncidentState:
        started = perf_counter()
        try:
            next_state = await self.process(state)
            next_state.audits.append(
                AuditRecord(
                    actor=self.name,
                    action="process",
                    status="success",
                    latency_ms=(perf_counter() - started) * 1000,
                )
            )
            next_state.updated_at = utc_now()
            return next_state
        except Exception as exc:  # fail closed at the workflow boundary
            state.errors.append(f"{self.name}: {type(exc).__name__}: {exc}")
            state.audits.append(
                AuditRecord(
                    actor=self.name,
                    action="process",
                    status="failed",
                    latency_ms=(perf_counter() - started) * 1000,
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            state.updated_at = utc_now()
            return state

    @abstractmethod
    async def process(self, state: IncidentState) -> IncidentState:
        """Apply this agent's transition to an incident."""
