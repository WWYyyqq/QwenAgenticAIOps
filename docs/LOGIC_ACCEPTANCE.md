# Logic acceptance — 2026-08-22

## v0.5 framework gate — 2026-08-23

- LangGraph `StateGraph` is the default runtime; native orchestration remains selectable.
- baseline, shadow, hybrid, and qwen_only conditional routes are covered by tests.
- incident-scoped `InMemorySaver` checkpoints are verified as development-only state.
- LangChain `ChatOpenAI` preserves the existing structured-LLM contract.
- model tools cannot bypass the allowlisted `ToolRegistry` boundary.
- 50 tests and Ruff pass after the framework migration.

Real local-model acceptance also passed for
`AIOps-case-0107-1651728277` through TGSphere artifact gate → D1 Replay →
REACR Top-5 → LangGraph → LangChain → Qwen3-14B-AWQ:

```text
status=rca_completed
top1=cartservice-0
trust=0.8667
evidence=d1-replay,tgsphere,threshold-monitor,deterministic-baseline,reacr
errors=[]
```

The first live attempt exposed that WSL's lowercase proxy variables did not
exclude IPv6 `::1`. The LangChain client now supplies an `httpx.AsyncClient`
with `trust_env=False`, matching the native client's local-only transport.

## Acceptance standard

This gate prioritizes executable correctness and truthful architecture over
benchmark improvement. It does not accept a component merely because a metric
file exists.

## Machine-checked contracts

`scripts/validate_system_contracts.py --check-qwen` passed all checks:

| Contract | Observed result |
|---|---|
| TGSphere artifact | 104 fixed test predictions, protocol `tgsphere-p0.1-v3`, seed 42 |
| TGSphere label isolation | runtime schema contains no evaluation labels |
| REACR artifact | 105 fixed case rankings |
| REACR Top-K catalog | Top-5 checked for every case, zero unmapped entities |
| D1 Replay alignment | all 105 case ID/timestamp pairs exactly match REACR |
| Dataset bridge | `AIOps` → `D1_raw_chain`, exact ID and timestamp identity |
| Shared evaluation scope | 35 cases, zero timestamp mismatches |
| Local Qwen | live OpenAI-compatible health check passed |

The report explicitly describes TGSphere and REACR as fixed prediction
artifact replay and Qwen as a live service.

## Real single-case acceptance

Sample `AIOps-case-0107-1651728277` was executed after the bridge hardening:

```text
TGSphere detected=true, score=3.2819207
  -> dataset bridge matched case_id=107 and timestamp=1651728277
  -> D1 Replay created label-free telemetry evidence
  -> monitor created AlertEvent
  -> baseline RCA created deterministic fallback
  -> REACR returned mapped Top-5
  -> local Qwen produced a schema-valid constrained selection
  -> trust gate accepted at 0.8667
  -> final status=rca_completed, top1=cartservice-0
```

The final ranking retained five entities:

1. `cartservice-0`
2. `node-4`
3. `node-1`
4. `currencyservice2-0`
5. `frontend-2`

The audit evidence sources were `d1-replay`, `tgsphere`, `threshold-monitor`,
`deterministic-baseline`, and `reacr`. There were no workflow errors, no
abstention, and no unsupported-case fallback.

## Automated regression suite

The repository passes 50 tests plus Ruff. The tests cover LangGraph routing,
development checkpointing, LangChain transport, deterministic
baseline behavior, structured LLM transport, tool restrictions, REACR and
TGSphere artifact validation, label isolation, Qwen-only isolation, Hybrid
Top-K preservation, dataset bridge rejection, anomaly gate ordering, anomaly
metrics, RCA metrics, and end-to-end missing-detection semantics.

## Remaining honest boundary

This gate proves the integration replay, not live inference from arbitrary raw
telemetry. A future live backend must load the TGSphere/REACR checkpoints and
reproduce each algorithm's original preprocessing without relying on official
case IDs. Until then, any claim of production real-time inference would be
incorrect.
