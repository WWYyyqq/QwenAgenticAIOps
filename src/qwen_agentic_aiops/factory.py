"""Construct a workflow from validated settings."""

from qwen_agentic_aiops.agents.baseline import BaselineRCAAgent, ThresholdMonitorAgent
from qwen_agentic_aiops.agents.hybrid_rca import HybridRCAAgent
from qwen_agentic_aiops.agents.qwen_only_rca import QwenOnlyRCAAgent
from qwen_agentic_aiops.agents.qwen_shadow_rca import QwenShadowRCAAgent
from qwen_agentic_aiops.config import Settings
from qwen_agentic_aiops.core.orchestrator import Orchestrator
from qwen_agentic_aiops.integrations.reacr import (
    REACRArtifactBackend,
    REACRTool,
    load_entity_mapping,
)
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
    if settings.agent_mode in {"shadow", "hybrid", "qwen_only"}:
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
        registered_tools = [
            MetricEvidenceTool(),
            BaselineRCATool(),
            ServiceTopologyTool({}),
            RecentChangesTool({}),
        ]
        if settings.reacr_enabled:
            mapping, mapping_sha256 = load_entity_mapping(
                settings.reacr_entity_mapping_path
            )
            backend = REACRArtifactBackend(
                settings.reacr_run_dir,
                allowed_root=settings.reacr_allowed_root,
                entity_mapping=mapping,
                entity_mapping_sha256=mapping_sha256,
            )
            registered_tools.append(REACRTool(backend))
        hybrid = HybridRCAAgent(
            client,
            ToolRegistry(registered_tools),
            reacr_top_k=settings.reacr_top_k,
        )
    elif settings.agent_mode == "qwen_only":
        hybrid = QwenOnlyRCAAgent(
            client,
            ToolRegistry(
                [
                    MetricEvidenceTool(),
                    ServiceTopologyTool({}),
                    RecentChangesTool({}),
                ]
            ),
        )

    return Orchestrator(
        monitor=ThresholdMonitorAgent(),
        primary_rca=(
            None if settings.agent_mode == "qwen_only" else BaselineRCAAgent()
        ),
        shadow_rca=shadow,
        hybrid_rca=hybrid,
    )
