"""Schema-validated, bounded execution for read-only evidence tools."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from enum import StrEnum
from time import perf_counter
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from qwen_agentic_aiops.models.events import AuditRecord, Evidence, IncidentState


class ToolStatus(StrEnum):
    SUCCESS = "success"
    REJECTED = "rejected"
    TIMEOUT = "timeout"
    FAILED = "failed"


class ToolExecution(BaseModel):
    """A bounded tool result that is safe to expose to a decision agent."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    status: ToolStatus
    evidence: list[Evidence] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
    error: str | None = None


class EvidenceTool(ABC):
    """Base class for allowlisted read-only tools."""

    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]

    def openai_spec(self) -> dict[str, object]:
        """Expose this tool as an OpenAI-compatible function schema."""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
            },
        }

    @abstractmethod
    async def run(self, arguments: BaseModel, state: IncidentState) -> list[Evidence]:
        """Return evidence without mutating incident state or external systems."""


class ToolRegistry:
    """Register and execute only explicitly approved evidence tools."""

    def __init__(
        self,
        tools: list[EvidenceTool] | None = None,
        *,
        timeout_seconds: float = 5.0,
        max_result_bytes: int = 32_768,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_result_bytes = max_result_bytes
        self._tools: dict[str, EvidenceTool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: EvidenceTool) -> None:
        """Register a unique, explicitly constructed tool instance."""

        if not tool.name or tool.name in self._tools:
            raise ValueError(f"Duplicate or empty tool name: {tool.name!r}")
        self._tools[tool.name] = tool

    def specs(self) -> list[dict[str, object]]:
        """Return stable function schemas for the registered tools."""

        return [self._tools[name].openai_spec() for name in sorted(self._tools)]

    def has(self, name: str) -> bool:
        """Return whether a tool is explicitly registered."""

        return name in self._tools

    async def execute(
        self,
        name: str,
        raw_arguments: dict[str, object],
        state: IncidentState,
    ) -> ToolExecution:
        """Validate, time-bound, size-bound, and classify a tool execution."""

        started = perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return self._record(
                state,
                self._result(
                    name,
                    ToolStatus.REJECTED,
                    started,
                    error=f"Tool is not registered: {name}",
                ),
            )

        try:
            arguments = tool.input_model.model_validate(raw_arguments)
        except ValidationError as exc:
            return self._record(
                state,
                self._result(
                    name,
                    ToolStatus.REJECTED,
                    started,
                    error=f"Invalid tool arguments: {exc.error_count()} validation error(s)",
                ),
            )

        try:
            evidence = await asyncio.wait_for(
                tool.run(arguments, state),
                timeout=self.timeout_seconds,
            )
            serialized_size = sum(len(item.model_dump_json().encode("utf-8")) for item in evidence)
            if serialized_size > self.max_result_bytes:
                return self._record(
                    state,
                    self._result(
                        name,
                        ToolStatus.REJECTED,
                        started,
                        error=(
                            f"Tool result exceeded {self.max_result_bytes} bytes "
                            f"({serialized_size} bytes returned)"
                        ),
                    ),
                )
            return self._record(
                state,
                self._result(name, ToolStatus.SUCCESS, started, evidence=evidence),
            )
        except TimeoutError:
            return self._record(
                state,
                self._result(
                    name,
                    ToolStatus.TIMEOUT,
                    started,
                    error=f"Tool exceeded {self.timeout_seconds:g}s timeout",
                ),
            )
        except Exception as exc:  # isolate adapter failures from the workflow
            return self._record(
                state,
                self._result(
                    name,
                    ToolStatus.FAILED,
                    started,
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )

    @staticmethod
    def _record(state: IncidentState, execution: ToolExecution) -> ToolExecution:
        """Register successful evidence and append a compact tool audit record."""

        known_ids = state.evidence_ids()
        if execution.status == ToolStatus.SUCCESS:
            state.evidence.extend(
                item for item in execution.evidence if item.evidence_id not in known_ids
            )
        state.audits.append(
            AuditRecord(
                actor=f"tool:{execution.tool_name}",
                action="read_evidence",
                status=execution.status.value,
                latency_ms=execution.latency_ms,
                detail=execution.error,
                metadata={
                    "evidence_ids": [item.evidence_id for item in execution.evidence],
                },
            )
        )
        return execution

    @staticmethod
    def _result(
        name: str,
        status: ToolStatus,
        started: float,
        *,
        evidence: list[Evidence] | None = None,
        error: str | None = None,
    ) -> ToolExecution:
        return ToolExecution(
            tool_name=name,
            status=status,
            evidence=evidence or [],
            latency_ms=(perf_counter() - started) * 1000,
            error=error,
        )
