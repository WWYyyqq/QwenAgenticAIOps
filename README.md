# QwenAgenticAIOps

QwenAgenticAIOps is an evidence-grounded multi-agent AIOps research platform.
It keeps monitoring, workflow state, risk policy, and actuation deterministic,
while a locally deployed Qwen model performs evidence collection, root-cause
reasoning, and remediation planning through constrained tools.

The project is designed for three reproducible research tracks:

- deterministic Multi-Agent AIOps baseline;
- algorithm-only anomaly detection and RCA backends;
- hybrid algorithm + local-LLM decision making.

## Current status

Version `0.1.0` implements the first three roadmap gates:

- a normalized incident contract and deterministic threshold/RCA baseline;
- an OpenAI-compatible client for a local Qwen vLLM endpoint;
- a fail-safe Qwen RCA shadow agent with structured output and audit traces.

The Qwen result is observational in this version. It does not replace the
primary RCA result and cannot execute remediation commands.

Active development branches:

- `codex/evidence-tools`: bounded read-only evidence registry (phase 3);
- `codex/hybrid-rca`: Qwen evidence fusion with deterministic trust and
  abstention policy (phase 4, stacked on phase 3).

## Architecture

```text
MetricObservation
       |
       v
ThresholdMonitorAgent ---> AlertEvent
       |
       v
BaselineRCAAgent --------> primary RCA
       |
       +-----------------> QwenShadowRCAAgent ---> shadow RCA + audit
                                                (never actuates)
```

The planned hybrid architecture adds evidence tools and independent adapters
for REACR and TGSphere. Each algorithm keeps its own preprocessing and model
input. Only its typed result crosses the agent boundary.

## Local Qwen

The default configuration expects `Qwen3-14B-AWQ` behind vLLM's
OpenAI-compatible API:

```bash
cp .env.example .env
export AIOPS_AGENT_MODE=shadow
export AIOPS_QWEN_BASE_URL=http://[::1]:8002/v1
export AIOPS_QWEN_MODEL=qwen3-14b-local
```

Port `8002` is reserved for vLLM so the AIOps FastAPI service can use `8000`.
The client uses JSON Schema constrained output. When Qwen is unavailable,
malformed, or times out, the deterministic primary result remains authoritative.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/python -m qwen_agentic_aiops.demo
```

Run the API:

```bash
.venv/bin/uvicorn qwen_agentic_aiops.api.main:app --host 127.0.0.1 --port 8000
```

With the local Qwen vLLM service running on port `8002`, exercise the real
structured decision path:

```bash
.venv/bin/python scripts/live_qwen_smoke.py --mode shadow
.venv/bin/python scripts/live_qwen_smoke.py --mode hybrid
```

Validate a fixed REACR V3 prediction artifact without exposing evaluation
labels to the decision layer:

```bash
.venv/bin/python scripts/reacr_artifact_smoke.py \
  --run-dir /path/to/reacr/run \
  --allowed-root /path/to/reacr/results \
  --case-id 105 \
  --case-timestamp 1651721971 \
  --top-k 5
```

Run a real D1 REACR → Qwen hybrid decision using a fixed entity mapping:

```bash
.venv/bin/python scripts/live_qwen_smoke.py \
  --mode hybrid \
  --service checkout-service \
  --reacr-run-dir /path/to/reacr/run \
  --reacr-allowed-root /path/to/reacr/results \
  --reacr-mapping configs/entity-mappings/aiops-d1.json \
  --dataset D1_raw_chain \
  --case-id 105 \
  --case-timestamp 1651721971 \
  --reacr-top-k 5
```

When REACR succeeds, the selected Qwen candidate must cite the registered
REACR evidence ID. A missing citation, unknown entity mapping, dataset drift,
or timestamp mismatch fails closed before `final_rca` can be produced.

Export label-free REACR rankings and evaluate one or more experiment groups:

```bash
.venv/bin/python scripts/export_reacr_predictions.py \
  --run-dir /path/to/reacr/run \
  --allowed-root /path/to/reacr/results \
  --entity-mapping configs/entity-mappings/aiops-d1.json \
  --output artifacts/evaluation/reacr.jsonl \
  --top-k 5

.venv/bin/python scripts/evaluate_rca_predictions.py \
  --ground-truth-csv /path/to/reacr/run/eval_predictions.csv \
  --entity-mapping configs/entity-mappings/aiops-d1.json \
  --predictions baseline=artifacts/evaluation/baseline.jsonl \
  --predictions reacr=artifacts/evaluation/reacr.jsonl \
  --predictions qwen_only=artifacts/evaluation/qwen-only.jsonl \
  --predictions hybrid=artifacts/evaluation/hybrid.jsonl
```

Only `evaluate_rca_predictions.py` reads `label_nodes`. Runtime agents and the
prediction exporters never import or receive ground truth.

## Modes

| Mode | Primary RCA | Qwen role | Safety |
|---|---|---|---|
| `baseline` | deterministic baseline | disabled | deterministic |
| `shadow` | deterministic baseline | observes and audits | deterministic |
| `hybrid` | evidence fusion | final grounded recommendation | planned |
| `llm_only` | Qwen | ablation only | planned, never default |

See [docs/ROADMAP.md](docs/ROADMAP.md) for the implementation plan and stage
gates.

## Provenance and licensing

This is a clean, independent implementation inspired by the public repository
[`bcefghj/multi-agent-aiops`](https://github.com/bcefghj/multi-agent-aiops).
That repository did not declare a license when this project was initialized,
so its source code is not copied or redistributed here. See [NOTICE](NOTICE).

Original code in this repository is licensed under Apache-2.0.
