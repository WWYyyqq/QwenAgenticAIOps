# TGSphere → REACR → Qwen Hybrid experiment — 2026-08-22

## v0.5 framework revalidation — 2026-08-23

The aggregate 35-case metrics below remain the fixed v0.4 experiment record.
After LangGraph became the default orchestrator and LangChain became the default
Qwen adapter, case `AIOps-case-0107-1651728277` was re-executed through the
complete artifact chain. It completed with Top-1 `cartservice-0`, trust 0.8667,
all five evidence sources, and no errors. Fifty regression tests additionally
cover the four graph modes and native fallbacks. This is migration acceptance,
not a claim that all 35 cases were rerun under v0.5.

## Scope and isolation boundary

This experiment uses the user's `TGSphere-main_TCS_v1` code and its fixed
AIOps-D1 optimized seed-42 run. TGSphere and REACR retain different
preprocessing and model inputs. They are not merged into one model: the agent
workflow receives only a typed TGSphere anomaly result and a typed REACR
ranking.

The source TGSphere `test_predictions.csv` contains labels because it is a
research evaluation output. `export_tgsphere_predictions.py` joins only safe
identity fields and writes a new runtime artifact containing:

- sample ID and window bounds;
- anomaly score and fixed-threshold decision;
- case ID/timestamp when encoded by the sample identity;
- hashes of the source config, prediction file, checkpoint, and split manifest.

The runtime adapter rejects `label`, `root`, `culprit`, `failure_type`, and
`fault_type`. Only the offline evaluation scripts read labels.

The two processing chains use different dataset identifiers (`AIOps` and
`D1_raw_chain`). `configs/dataset-bridges/aiops-d1.json` explicitly declares
their common AIOps-D1 incident identity. The gate requires both `case_id` and
`case_timestamp` to match; the current preflight finds 35 shared cases and zero
timestamp mismatches.

This result is an artifact replay for TGSphere and REACR. Their predictions
were produced by the real trained models, but the integration command reads
fixed, hashed outputs rather than re-running both checkpoints. Qwen inference
is live through the local vLLM service. In v0.5, LangGraph controls the Agent
route and LangChain performs the structured model call.

## Fixed protocol

- TGSphere code version: `main_TCS_v1`.
- TGSphere run: optimized seed 42, not the best seed selected by test score.
- Split protocol: `tgsphere-p0.1-v3`, split seed 20260427.
- Test windows: 104 (63 anomaly, 41 normal).
- Threshold: 80th percentile of training-normal scores.
- REACR scope: fixed D1 cases 105–209.
- Shared TGSphere-test/REACR scope: 35 anomaly cases.
- Hybrid candidate pool: five REACR candidates, preserved by Hybrid v3.
- Qwen: local Qwen3-14B-AWQ through the existing vLLM service.

## Anomaly detection result

| Metric | Value |
|---|---:|
| Accuracy | 0.6250 |
| Precision | 0.7727 |
| Recall | 0.5397 |
| F1 | 0.6355 |
| Specificity | 0.7561 |
| ROC-AUC | 0.6620 |
| Average precision | 0.7805 |
| TN / FP / FN / TP | 31 / 10 / 29 / 34 |

The reported 299-second detection delay is a replay-window proxy
(`window_end - case_timestamp`), not live streaming wall-clock delay. It must
not be interpreted as measured online alert latency.

## End-to-end result

Of 35 shared-scope anomaly cases, TGSphere triggered 22 and missed 13. All 22
triggered cases completed Hybrid RCA; none failed or abstained. Ten normal
windows produced false anomaly incidents. Twelve detected anomaly cases were
outside the current REACR 105–209 artifact and were recorded as unsupported,
not silently discarded.

| RCA scope | Cases | Coverage | HR@1 | HR@3 | HR@5 | MRR | Mean RCA latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conditional on TGSphere trigger | 22 | 1.0000 | 0.9545 | 0.9545 | 0.9545 | 0.9545 | 3235.0 ms |
| Full shared pipeline | 35 | 0.6286 | 0.6000 | 0.6000 | 0.6000 | 0.6000 | 3235.0 ms* |

`*` Mean RCA latency covers only executed RCA requests. Detection misses have
no RCA latency.

HR@1, HR@3, and HR@5 are equal in this slice for a data-dependent reason: 21
of the 22 executed cases hit at rank 1, while case 193 did not contain a true
frontend entity anywhere in the retained Top-5. The exported rankings contain
five unique candidates, so equality is not caused by the earlier Hybrid v2
single-candidate truncation.

## Qwen-only isolation check

The live case-105 Qwen-only smoke test produced a five-candidate, deduplicated
ranking. Its audit recorded `primary_top1=null`, zero REACR evidence, and only
`d1-replay` plus `threshold-monitor` evidence sources. The workflow graph skips
the baseline RCA entirely in this mode, and its tool registry rejects baseline
or REACR tools.

## Limitations and next gates

This is one prespecified seed, not a five-seed uncertainty estimate. The
TGSphere source run is weakly supervised, and the current normal false-positive
path lacks a live generic RCA backend because fixed REACR artifacts are
case-indexed. The next defensible experiment should replay all five fixed
TGSphere seeds, preserve the same split, report paired confidence intervals,
and add a live REACR inference adapter for arbitrary triggered windows.
