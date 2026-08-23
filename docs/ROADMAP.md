# QwenAgenticAIOps implementation roadmap

## 1. Objective

Retain a reproducible multi-agent AIOps control plane while adding a local Qwen
decision layer. TGSphere and REACR remain independent algorithm services with
their own preprocessing. The system exchanges typed incident and algorithm
result contracts rather than shared model tensors.

Current implementation status (`v0.5.0`): phases 0–5, Phase 7, and Phase 9 are
implemented. Phase 8 has a 105-case RCA slice and a 104-window anomaly-gated
end-to-end slice. Qwen-only isolation and Top-K-preserving Hybrid output are
implemented. LangGraph is the default orchestrator and LangChain is the default
local-Qwen adapter, with native fallbacks retained. Phase 6 remediation planning
remains open.

## 2. Non-negotiable invariants

1. An LLM recommendation and an executable action are different objects.
2. Qwen cannot issue arbitrary shell, Kubernetes, database, or network calls.
3. Every root-cause decision must cite registered evidence identifiers.
4. Invalid output, timeout, or model outage fails closed to the deterministic
   baseline or human review.
5. `llm_only` exists only for ablation and is never the production default.
6. Dataset labels are evaluation inputs and are never exposed to Qwen during
   operational inference.

## 3. Target flow

```text
telemetry -> monitor -> triage -> evidence tools -> hybrid RCA
          -> remediation proposal -> deterministic policy -> dry-run/approval
```

One Qwen service is shared by role-specific agents. Roles are separated by
prompt, schema, allowed tools, and audit identity, not by deploying duplicate
model weights.

## 4. Phases and exit gates

### Phase 0 — reproducible baseline

Deliverables:

- normalized `MetricObservation`, `AlertEvent`, `IncidentState`, and RCA models;
- deterministic monitor and baseline RCA agents;
- an explicit orchestrator and deterministic tests;
- a source/provenance notice and open-source license.

Exit gate:

- the same input produces byte-equivalent decision content;
- tests run without Qwen, a GPU, or external infrastructure.

### Phase 1 — local Qwen transport

Deliverables:

- an OpenAI-compatible asynchronous client;
- model discovery/health check;
- JSON Schema structured output;
- bounded retries, timeout, and redacted error handling;
- a fake client for offline tests.

Exit gate:

- normal, malformed, timeout, and offline cases are tested;
- secrets never appear in logs or audit records.

### Phase 2 — RCA shadow mode

Deliverables:

- role-specific RCA prompt and typed decision schema;
- Qwen receives alert facts and the primary RCA as evidence;
- Qwen output is stored separately as `shadow_rca`;
- prompt/model/version/latency/status are audited;
- Qwen failure cannot alter the primary result.

Exit gate:

- deterministic and Qwen results can be compared on replay data;
- nonexistent evidence references are rejected;
- the shadow agent has no actuation capability.

### Phase 3 — evidence tool layer

Read-only tools:

- `get_metric_window`;
- `get_anomalous_metrics`;
- `get_service_logs`;
- `get_trace_summary`;
- `get_service_topology`;
- `list_recent_changes`;
- `query_runbook`;
- `run_baseline_rca`.

Every tool has input/output schemas, timeout, size bounds, provenance, and an
evidence ID. Log and trace text is treated as untrusted data.

Exit gate:

- calls are replayable and audited;
- unknown tools and parameters are rejected;
- tool loops and result sizes are bounded.

### Phase 4 — hybrid RCA

Inputs:

- baseline RCA candidates;
- REACR rankings when available;
- metric/log/trace/topology/change evidence.

Qwen selects and explains candidates, while the system computes final trust
from algorithm agreement, evidence coverage, temporal consistency, topology
validity, and historical priors. Qwen's self-reported confidence is metadata,
not the authorization score.

Exit gate:

- root causes must exist in the service/entity catalog;
- conclusions cite valid evidence;
- conflicts can result in explicit abstention;
- HR@K and MRR are evaluated against the baseline.

### Phase 5 — REACR adapter

REACR owns its preprocessing, model artifacts, time windows, and entity mapping.
The adapter returns only a versioned `RCAAlgorithmResult` containing rankings,
scores, provenance, runtime, and artifact references.

Exit gate:

- offline artifact and live inference backends share one contract;
- adapter failure is isolated from the orchestrator;
- output entities map into the AIOps catalog.

### Phase 6 — Qwen remediation planning

Qwen may select only registered playbook IDs and typed parameters. A separate
deterministic policy validates applicability, blast radius, service criticality,
change window, approval level, and circuit-breaker state. Execution remains
dry-run until an explicit later release gate.

Exit gate:

- arbitrary commands are impossible by schema and implementation;
- unknown playbooks and unsafe parameters are rejected;
- high-risk actions always require human approval.

### Phase 7 — TGSphere adapter

TGSphere owns its preprocessing and emits a versioned
`AnomalyAlgorithmResult`. It can run as monitor shadow or primary backend and
does not depend on REACR.

Exit gate:

- TGSphere output maps into the normalized alert contract;
- baseline, shadow, and active detector modes are reproducible;
- anomaly and RCA metrics remain separately measurable.

### Phase 8 — evaluation and hardening

Ablations:

1. deterministic baseline;
2. REACR only;
3. Qwen only;
4. REACR + registered evidence + Qwen;
5. baseline monitor versus TGSphere monitor.

Metrics include anomaly precision/recall/F1/AUC/delay, RCA HR@1/3/5 and MRR,
evidence validity, hallucinated entity/action rate, abstention quality, tool
success, structured-output success, latency, and unsafe-action interception.

Fault injection covers model outage, timeout, malformed JSON, unknown tools,
prompt injection in telemetry, stale artifacts, algorithm disagreement, and
repeated remediation proposals.

### Phase 9 — LangGraph and LangChain runtime

Implemented deliverables:

- LangGraph `StateGraph` nodes and conditional routes for all four Agent modes;
- incident-scoped `InMemorySaver` for development checkpoint inspection;
- LangChain `ChatOpenAI` adapter for local vLLM structured output;
- independent native/LangGraph and native/LangChain fallback switches;
- compiled Mermaid graph export;
- native-versus-graph behavior tests and a real case-107 migration smoke.

Remaining production gate:

- replace in-memory checkpoints with a durable saver and verify pause/resume,
  retention, encryption, and multi-process ownership.

## 5. Release gates

- `v0.1`: phases 0–2, Qwen shadow only.
- `v0.2`: evidence tools and hybrid RCA.
- `v0.3`: REACR adapter and RCA evaluation.
- `v0.4`: TGSphere adapter, Qwen-only ablation, and end-to-end evaluation.
- `v0.5`: LangGraph orchestration, LangChain local-Qwen adapter, checkpoints,
  native fallbacks, and framework-equivalence acceptance.
- `v0.6`: TGSphere live inference backend and artifact equivalence.
- `v0.7`: REACR live inference backend and artifact equivalence.
- `v0.8`: remediation proposal with human approval and dry-run policy.
- `v1.0`: documented deployment, safety report, reproducible benchmark bundle.
