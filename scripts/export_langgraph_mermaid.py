"""Print the compiled AIOps LangGraph as Mermaid source."""

import argparse

from qwen_agentic_aiops.config import Settings
from qwen_agentic_aiops.factory import build_langgraph_workflow


def parse_args() -> argparse.Namespace:
    """Parse the graph mode to render."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["baseline", "shadow", "hybrid", "qwen_only"],
        default="hybrid",
    )
    return parser.parse_args()


def main() -> None:
    """Compile the selected graph and write Mermaid to standard output."""

    args = parse_args()
    workflow = build_langgraph_workflow(
        Settings(
            agent_mode=args.mode,
            graph_checkpointing=False,
            reacr_enabled=False,
        )
    )
    print(workflow.graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
