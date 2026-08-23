# QwenAgenticAIOps

QwenAgenticAIOps is an evidence-grounded multi-agent AIOps research platform.
It keeps monitoring, workflow state, risk policy, and actuation deterministic,
while a locally deployed Qwen model performs evidence-grounded root-cause
selection and explanation. Tools remain allowlisted and remediation is not executed.

The project is designed for three reproducible research tracks:

- deterministic Multi-Agent AIOps baseline;
- algorithm-only anomaly detection and RCA backends;
- hybrid algorithm + local-LLM decision making.

## Current status

Version `0.5.0` implements roadmap phases 0–5, the independent TGSphere
adapter/evaluation boundary, and the first anomaly-gated end-to-end D1 slice:

- normalized incident contracts and a deterministic monitor/RCA baseline;
- an OpenAI-compatible client for local `Qwen3-14B-AWQ` through vLLM;
- shadow and policy-gated Hybrid RCA agents with structured audit traces;
- bounded read-only evidence tools;
- a label-isolated REACR V3 prediction-artifact adapter;
- a compact D1 Replay manifest that converts trusted DeepHunt samples into
  runtime observations without exposing ground truth;
- a telemetry-only Qwen RCA ablation that cannot access baseline or REACR;
- a Top-K-preserving Hybrid v3 reranker;
- label-free TGSphere `main_TCS_v1` artifact export and anomaly metrics;
- TGSphere → REACR → Qwen Hybrid replay and joint evaluation commands;
- a LangGraph `StateGraph` runtime with incident-scoped development checkpoints;
- a LangChain `ChatOpenAI` adapter for structured local-Qwen decisions;
- native orchestrator and HTTP-client fallbacks for behavioral A/B verification.

Qwen can make the final Hybrid recommendation, but it cannot execute
remediation. Missing required evidence, unknown entities, malformed output, or
low system trust fails closed to human review.

For the complete Chinese architecture, tutorials, 100 interview questions,
STAR answer, and resume templates, start from the
[`docs` documentation center](docs/README.md).

The present benchmark integration replays fixed TGSphere and REACR prediction
artifacts; only Qwen inference is live. This is intentional and auditable, not
a claim that both research models are re-executed for every replay command.
See [`docs/ARCHITECTURE_TRUTH.md`](docs/ARCHITECTURE_TRUTH.md) and the Chinese
[`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md) for exact model and data
boundaries. The latest executable gate is recorded in
[`docs/LOGIC_ACCEPTANCE.md`](docs/LOGIC_ACCEPTANCE.md).
For a one-page maturity assessment and interview-safe claim boundary, see
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).

## Architecture

```text
TGSphere anomaly artifact ---> anomaly gate
                                  |
MetricObservation <---------------+
       |
       v
LangGraph StateGraph / native fallback
       |
ThresholdMonitorAgent ---> AlertEvent
       |
       v
BaselineRCAAgent --------> primary RCA -----------+
       |                                          |
       +--> registered evidence tools             v
       |       +--> D1 replay evidence       HybridRCAAgent --> final RCA/audit
       |       +--> REACR ranking                 |
       |                                          +--> trust/abstention policy
       +-----------------> QwenShadowRCAAgent ---> shadow RCA + audit
                                                (never actuates)
```

TGSphere and REACR keep their own preprocessing and model inputs. Only typed,
label-free results and bounded evidence cross the agent boundary.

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

The default v0.5 runtime selects LangGraph and LangChain. Switch either layer
independently when diagnosing behavior:

```bash
export AIOPS_WORKFLOW_ENGINE=langgraph  # or native
export AIOPS_LLM_CLIENT=langchain       # or native
export AIOPS_GRAPH_CHECKPOINTING=true
```

See [`docs/LANGGRAPH_RUNTIME.md`](docs/LANGGRAPH_RUNTIME.md) for the compiled
nodes, conditional edges, checkpoint scope, and ScholarMind comparison.
The migration rationale, proxy failure, and acceptance evidence are recorded in
[`docs/V0_5_RELEASE_NOTES.md`](docs/V0_5_RELEASE_NOTES.md).

Reuse the already deployed ScholarMind vLLM environment and model weights on
the project-specific port:

```bash
./scripts/start_local_qwen.sh
```

Override `AIOPS_VLLM_BIN`, `AIOPS_QWEN_MODEL_DIR`, `AIOPS_QWEN_HOST`, or
`AIOPS_QWEN_PORT` when the local layout differs. No model weights are copied
into this repository.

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

## D1 Replay

Build the compact runtime manifest with the trusted DeepHunt environment. The
builder reads only `case_id` and `case_timestamp` from the REACR case index and
uses the published D1 feature layout (110 metric, 9 trace, 11 log features):

```bash
/path/to/DeepHunt/DeepHunt-env/bin/python scripts/build_d1_replay_manifest.py \
  --trusted-root /path/to/DeepHunt \
  --samples /path/to/DeepHunt/data/D1/D1/samples/test_samples.pkl \
  --node-hash /path/to/DeepHunt/data/D1/D1/graphs_info/node_hash.pkl \
  --case-index /path/to/reacr/run/eval_predictions.csv \
  --output artifacts/datasets/d1-replay-v1.json
```

Replay all cases through the deterministic observation baseline:

```bash
.venv/bin/python scripts/replay_d1_rca.py \
  --mode baseline \
  --manifest artifacts/datasets/d1-replay-v1.json \
  --manifest-allowed-root artifacts \
  --output artifacts/evaluation/baseline-d1.jsonl \
  --overwrite
```

With Qwen on port `8002`, run the REACR + Qwen Hybrid group and persist both
predictions and label-free decision audits:

```bash
.venv/bin/python scripts/replay_d1_rca.py \
  --mode hybrid \
  --manifest artifacts/datasets/d1-replay-v1.json \
  --manifest-allowed-root artifacts \
  --output artifacts/evaluation/hybrid-d1.jsonl \
  --audit-output artifacts/evaluation/hybrid-d1-audit.jsonl \
  --reacr-run-dir /path/to/reacr/run \
  --reacr-allowed-root /path/to/reacr/results \
  --reacr-mapping configs/entity-mappings/aiops-d1.json \
  --overwrite
```

Use `--resume` for an interrupted batch. Generated manifests and evaluation
records remain local under the ignored `artifacts/` directory. See
[`docs/D1_REPLAY_EXPERIMENT.md`](docs/D1_REPLAY_EXPERIMENT.md) for the current
105-case result and its limitations.

## TGSphere and end-to-end replay

Export a TGSphere `main_TCS_v1` run without copying evaluation labels into the
runtime artifact, then evaluate labels only in the offline boundary:

```bash
.venv/bin/python scripts/export_tgsphere_predictions.py \
  --run-dir /path/to/TGSphere/results/fixed-run \
  --allowed-root /path/to/TGSphere/results \
  --output-dir artifacts/tgsphere/aiops-d1-seed42 \
  --algorithm-version main_TCS_v1

.venv/bin/python scripts/evaluate_anomaly_predictions.py \
  --split-manifest /path/to/fixed-run/split_manifest.json \
  --predictions tgsphere=artifacts/tgsphere/aiops-d1-seed42/predictions.jsonl
```

Run the complete anomaly-gated chain and jointly evaluate detection and RCA:

```bash
.venv/bin/python scripts/replay_tgsphere_reacr_qwen.py \
  --tgsphere-artifact artifacts/tgsphere/aiops-d1-seed42 \
  --tgsphere-allowed-root artifacts \
  --d1-manifest artifacts/datasets/d1-replay-v1.json \
  --d1-allowed-root artifacts \
  --reacr-run-dir /path/to/reacr/run \
  --reacr-allowed-root /path/to/reacr/results \
  --reacr-mapping configs/entity-mappings/aiops-d1.json \
  --output artifacts/evaluation/e2e.jsonl --overwrite
```

See [`docs/TGSPHERE_E2E_EXPERIMENT.md`](docs/TGSPHERE_E2E_EXPERIMENT.md) for
the exact fixed-seed result, metric definitions, and limitations.

Validate all runtime contracts—including dataset identity, artifact hashes,
case/timestamp alignment, Top-K entity mapping, and optional local Qwen health:

```bash
.venv/bin/python scripts/validate_system_contracts.py \
  --tgsphere-artifact artifacts/tgsphere/aiops-d1-seed42 \
  --tgsphere-allowed-root artifacts \
  --d1-manifest artifacts/datasets/d1-replay-v1.json \
  --d1-allowed-root artifacts \
  --reacr-run-dir /path/to/reacr/run \
  --reacr-allowed-root /path/to/reacr/results \
  --reacr-mapping configs/entity-mappings/aiops-d1.json \
  --check-qwen
```

## Modes

| Mode | Primary RCA | Qwen role | Safety |
|---|---|---|---|
| `baseline` | deterministic baseline | disabled | deterministic |
| `shadow` | deterministic baseline | observes and audits | deterministic |
| `hybrid` | evidence fusion | final grounded recommendation | required citations + trust gate |
| `qwen_only` | none | telemetry-only Qwen ablation | no baseline/REACR tools |

See [docs/ROADMAP.md](docs/ROADMAP.md) for the implementation plan and stage
gates.

## Provenance and licensing

This is a clean, independent implementation inspired by the public repository
[`bcefghj/multi-agent-aiops`](https://github.com/bcefghj/multi-agent-aiops).
That repository did not declare a license when this project was initialized,
so its source code is not copied or redistributed here. See [NOTICE](NOTICE).

Original code in this repository is licensed under Apache-2.0.
