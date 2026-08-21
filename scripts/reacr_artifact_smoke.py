#!/usr/bin/env python3
"""Validate and query one fixed REACR V3 prediction artifact."""

from __future__ import annotations

import argparse

from qwen_agentic_aiops.integrations.reacr import REACRArtifactBackend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--allowed-root", required=True)
    parser.add_argument("--case-id", required=True, type=int)
    parser.add_argument("--case-timestamp", required=True, type=int)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    backend = REACRArtifactBackend(args.run_dir, allowed_root=args.allowed_root)
    result = backend.predict(
        case_id=args.case_id,
        case_timestamp=args.case_timestamp,
        top_k=args.top_k,
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
