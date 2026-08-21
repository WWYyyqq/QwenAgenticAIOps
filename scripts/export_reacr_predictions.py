#!/usr/bin/env python3
"""Export label-free REACR rankings to the common RCA evaluation JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path

from qwen_agentic_aiops.evaluation.rca import RCAPrediction
from qwen_agentic_aiops.integrations.reacr import (
    REACRArtifactBackend,
    load_entity_mapping,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--allowed-root", required=True)
    parser.add_argument("--entity-mapping", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    mapping, mapping_sha256 = load_entity_mapping(args.entity_mapping)
    backend = REACRArtifactBackend(
        args.run_dir,
        allowed_root=args.allowed_root,
        entity_mapping=mapping,
        entity_mapping_sha256=mapping_sha256,
    )
    predictions: list[RCAPrediction] = []
    for case_id, case_timestamp in backend.case_references():
        result = backend.predict(
            case_id=case_id,
            case_timestamp=case_timestamp,
            top_k=args.top_k,
        )
        unmapped = [item.native_entity for item in result.rankings if not item.mapped_service]
        if unmapped:
            raise ValueError(
                f"case {case_id} contains unmapped entities: {', '.join(unmapped)}"
            )
        predictions.append(
            RCAPrediction(
                case_id=case_id,
                ranked_entities=[item.mapped_service for item in result.rankings],
                latency_ms=result.runtime_ms,
            )
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(item.model_dump_json() + "\n" for item in predictions),
        encoding="utf-8",
    )
    print(f"exported {len(predictions)} label-free REACR predictions to {output}")


if __name__ == "__main__":
    main()
