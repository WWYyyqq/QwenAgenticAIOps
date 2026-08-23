# D1 Replay experiment — 2026-08-21

## v0.5 framework migration note — 2026-08-23

The 105-case tables below are preserved historical experiment results; they
were not silently relabeled as a full LangGraph/LangChain rerun. The v0.5
migration is validated by 50 regression tests covering native/graph behavior,
all four Agent modes, checkpointing, and LangChain structured output, plus a
real local-Qwen case-107 end-to-end smoke. A future full 105-case v0.5 rerun
must write a new prediction group and report it separately.

## Scope

This experiment validates the first label-isolated D1 path through the current
control plane. It is an RCA case replay, not an end-to-end anomaly-detection
benchmark. Case boundaries trigger the monitor deterministically. TGSphere
subsequently replaced that trigger in the separate v0.4 anomaly-detection track;
the tables in this document remain the RCA-only record.

The evaluated groups are:

1. the D1 Replay observation baseline;
2. the fixed REACR V3 artifact ranking;
3. REACR evidence fused by local Qwen3-14B-AWQ and the deterministic trust
   policy.

## Data boundary

- Dataset identifier: `D1_raw_chain`.
- Evaluated cases: 105 (`case_id` 105–209).
- D1 tensor shape: 46 entities × 130 features.
- Published modality layout: 110 metric, 9 trace, and 11 log features.
- Replay window: 600 seconds around each case timestamp.
- Reference statistics use samples strictly before the first replay window.
- Each manifest case stores the eight highest entity-level deviations. For
  each entity, the feature with the largest absolute robust deviation is kept.
- The runtime manifest stores only IDs, timestamps, observation summaries, and
  source hashes. It rejects `label_nodes`, `failure_type`, `cmdb_id`, `root`,
  and other evaluation-only fields before schema validation.

The DeepHunt pickle files are loaded only by the offline trusted builder. The
runtime service has no DGL, Torch, or DeepHunt dependency. REACR retains its own
preprocessing and receives no Replay tensor.

## Reproducible results

All groups contain 105 predictions and are evaluated by the same label-aware
offline command. Abstentions and missing predictions count as misses.

| Group | HR@1 | HR@3 | HR@5 | MRR | Abstain | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| Replay baseline | 0.5238 | 0.5238 | 0.5238 | 0.5238 | 0.0000 | 0.06 ms |
| REACR | 0.9143 | 0.9619 | 0.9714 | 0.9389 | 0.0000 | 0.03 ms* |
| Hybrid prompt v1 | 0.6190 | 0.6476 | 0.6476 | 0.6333 | 0.2952 | 4705.25 ms |
| Hybrid prompt v2 | 0.9143 | 0.9143 | 0.9143 | 0.9143 | 0.0000 | 3143.03 ms |

`*` REACR latency above is artifact lookup time, not model training or live
inference latency.

Hybrid prompt v1 failed closed on 31 cases because Qwen omitted the required
REACR evidence ID from the selected candidate. Prompt v2 makes the citation
contract explicit and implements one constrained regeneration attempt without
automatically adding citations. In the final run:

- 105/105 decisions were accepted;
- every selected decision cited its registered REACR evidence;
- every case contained exactly one REACR evidence record;
- no runtime errors occurred;
- no correction retry was needed after the stronger first-pass prompt;
- system trust ranged from 0.6333 to 0.8667 (mean 0.7127);
- Hybrid and REACR Top-1 agreed on all 105 cases;
- invalid-entity rate was zero.

## Interpretation

The current Hybrid path is safe and reproducible, but it does not yet improve
root-cause accuracy over REACR. Qwen selected the REACR Top-1 in every case. It
adds evidence-grounded explanation, schema enforcement, and decision auditing,
not a measurable ranking gain in this run.

Hybrid v2 emits one selected candidate, so its HR@3/5 and MRR cannot retain the
extra correct candidates present in the REACR Top-5. This is a representation
loss at the agent boundary, not a regression in the underlying REACR model.

Hybrid v3 removes that representation loss. Qwen selects one service from the
fixed REACR Top-K pool, and deterministic fusion emits the selected service
first followed by every remaining REACR candidate in original order. A live
case-105 smoke test emitted all five candidates and retained mandatory REACR
citation. A complete v3 105-case RCA-only rerun is intentionally not inferred
from this one-case validation; the anomaly-gated v3 result is reported in the
separate end-to-end experiment document.

## Next experiment gates

1. Re-run the fixed 105-case groups under v0.5 and compare predictions against
   the recorded native-runtime artifacts before making framework-neutral claims.
2. Add topology, trace, log, and change evidence with real D1 provenance rather
   than opaque feature indices.
3. Measure Top-K coverage, REACR/Hybrid rank changes, citation validity,
   hallucinated entities, correction retries, trust calibration, and latency.
4. Run the Qwen-only ablation over the full fixed 105-case RCA slice.
5. Repeat the anomaly-gated experiment across the five prespecified TGSphere
   seeds and report paired uncertainty instead of selecting the best test seed.
