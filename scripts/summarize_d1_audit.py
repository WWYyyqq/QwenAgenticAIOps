#!/usr/bin/env python3
"""Summarize label-free D1 Hybrid audit and REACR agreement records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

from qwen_agentic_aiops.evaluation.rca import load_prediction_jsonl


def load_audits(path: str | Path) -> list[dict[str, object]]:
    values: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if value.get("schema_version") != "d1-rca-audit/v1":
                raise ValueError(f"unexpected audit schema on line {line_number}")
            values.append(value)
    if not values:
        raise ValueError("audit file is empty")
    ids = [int(item["case_id"]) for item in values]
    if len(set(ids)) != len(ids):
        raise ValueError("audit file contains duplicate case IDs")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", required=True)
    parser.add_argument("--hybrid-predictions", required=True)
    parser.add_argument("--reacr-predictions", required=True)
    args = parser.parse_args()

    audits = load_audits(args.audit)
    hybrid = {
        item.case_id: item for item in load_prediction_jsonl(args.hybrid_predictions)
    }
    reacr = {
        item.case_id: item for item in load_prediction_jsonl(args.reacr_predictions)
    }
    audit_ids = {int(item["case_id"]) for item in audits}
    if set(hybrid) != audit_ids or set(reacr) != audit_ids:
        raise ValueError("audit, Hybrid, and REACR case sets must match")

    trusts = [
        float(item["system_trust"])
        for item in audits
        if item["system_trust"] is not None
    ]
    latencies = [float(item["latency_ms"]) for item in audits]
    top1_agreements = 0
    for case_id in audit_ids:
        hybrid_ranking = hybrid[case_id].ranked_entities
        reacr_ranking = reacr[case_id].ranked_entities
        if hybrid_ranking and reacr_ranking and hybrid_ranking[0] == reacr_ranking[0]:
            top1_agreements += 1

    output = {
        "case_count": len(audits),
        "accepted_count": sum(bool(item["decision_accepted"]) for item in audits),
        "abstain_count": sum(bool(item["abstain"]) for item in audits),
        "cases_with_errors": sum(bool(item["errors"]) for item in audits),
        "all_selected_cite_reacr": all(
            bool(item["selected_cites_all_reacr"]) for item in audits
        ),
        "all_have_one_reacr_evidence": all(
            int(item["reacr_evidence_count"]) == 1 for item in audits
        ),
        "citation_retry_count": sum(
            bool(item.get("mandatory_citation_retries")) for item in audits
        ),
        "citation_retry_failure_count": sum(
            "failed" in item.get("mandatory_citation_retries", []) for item in audits
        ),
        "mean_system_trust": fmean(trusts) if trusts else None,
        "minimum_system_trust": min(trusts) if trusts else None,
        "maximum_system_trust": max(trusts) if trusts else None,
        "mean_latency_ms": fmean(latencies),
        "hybrid_reacr_top1_agreement": top1_agreements / len(audit_ids),
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
