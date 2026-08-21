"""Construct a workflow from validated settings."""

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.agents.hybrid_rca import HybridRCAAgent
from qwen_agentic_aiops.agents.qwen_shadow_rca import QwenShadowRCAAgent
from qwen_agentic_aiops.config import Settings
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.llm.client import OpenAICompatibleClient
from qwen_agentic_aiops.tools.builtin import (
    BaselineRCATool,
    MetricEvidenceTool,
    RecentChangesTool,
    ServiceTopologyTool,
)
from qwen_agentic_aiops.tools.registry import ToolRegistry


def build_orchestrator(settings: Settings) -> Orchestrator:
    """Build a baseline or Qwen-shadow workflow."""

    shadow = None
    hybrid = None
    if settings.agent_mode in {"shadow", "hybrid"}:
        client = OpenAICompatibleClient(
            base_url=settings.qwen_base_url,
            api_key=settings.qwen_api_key,
            model=settings.qwen_model,
            timeout_seconds=settings.qwen_timeout_seconds,
            max_retries=settings.qwen_max_retries,
            temperature=settings.qwen_temperature,
        )
    if settings.agent_mode == "shadow":
        shadow = QwenShadowRCAAgent(client)
    elif settings.agent_mode == "hybrid":
        tools = ToolRegistry(
            [
                MetricEvidenceTool(),
                BaselineRCATool(),
                ServiceTopologyTool({}),
                RecentChangesTool({}),
            ]
        )
        hybrid = HybridRCAAgent(client, tools)

    return Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=BaselineRCAAgent(),
        shadow_rca=shadow,
        hybrid_rca=hybrid,
    )
