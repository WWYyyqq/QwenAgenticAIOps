# 04｜TGSphere、REACR 与 Qwen 集成

集成遵循“检测先门控、RCA 后定位、Qwen 最后基于证据决策”的逻辑顺序，同时保留两个论文模型各自的预处理。

## 1. 当前端到端路径

```text
TGSphere prediction artifact
        ↓ anomalous only
D1 Runtime Observation
        ↓
LangGraph StateGraph
        ↓
ThresholdMonitorAgent + BaselineRCAAgent
        ↓
REACR Top-K Evidence Tool
        ↓
LangChain + Qwen Hybrid RCA + Trust Policy
        ↓
Prediction JSONL + Audit JSONL
```

TGSphere 和 REACR 是真实模型的固定预测结果；Qwen、Agent、工具、策略和审计在回放时实时执行。

## 2. 先做系统预检

```bash
.venv/bin/python scripts/validate_system_contracts.py \
  --tgsphere-artifact artifacts/tgsphere/aiops-d1-seed42 \
  --tgsphere-allowed-root artifacts \
  --d1-manifest artifacts/datasets/d1-replay-v1.json \
  --d1-allowed-root artifacts \
  --reacr-run-dir /home/wyq111/shiyan/DeepHunt/res/reacr_rca_current_full_d1_time_strict \
  --reacr-allowed-root /home/wyq111/shiyan/DeepHunt/res \
  --reacr-mapping configs/entity-mappings/aiops-d1.json \
  --check-qwen
```

预检同时验证工件协议、路径边界、case 对齐、映射和 Qwen 健康状态。预检失败时不要继续跑批量实验。

## 3. 跑一个可解释个案

```bash
.venv/bin/python scripts/replay_tgsphere_reacr_qwen.py \
  --tgsphere-artifact artifacts/tgsphere/aiops-d1-seed42 \
  --tgsphere-allowed-root artifacts \
  --d1-manifest artifacts/datasets/d1-replay-v1.json \
  --d1-allowed-root artifacts \
  --dataset-bridge configs/dataset-bridges/aiops-d1.json \
  --dataset-bridge-allowed-root configs \
  --reacr-run-dir /home/wyq111/shiyan/DeepHunt/res/reacr_rca_current_full_d1_time_strict \
  --reacr-allowed-root /home/wyq111/shiyan/DeepHunt/res \
  --reacr-mapping configs/entity-mappings/aiops-d1.json \
  --reacr-top-k 5 \
  --sample-id AIOps-case-0107-1651728277 \
  --output artifacts/evaluation/demo-case107.jsonl \
  --audit-output artifacts/evaluation/demo-case107-audit.jsonl \
  --overwrite
```

检查输出时至少回答四个问题：

1. TGSphere 是否判异常并允许进入 RCA？
2. REACR Top-K 是否对应同一 case 和时间戳？
3. Qwen 选择的候选是否引用 REACR/遥测证据？
4. 最终状态是 `rca_completed` 还是 `needs_human_review`？

## 4. 为什么 HR@1/3/5 会相同

在当前 22 个触发个案中，21 个命中都发生在 Rank 1；另一个个案的真值不在 Top 5。因此三个条件 HR 都是 21/22。这是排名分布的结果，不是评估器把 Top-K 截成 Top-1。

## 5. 同时报告检测和定位

端到端结果需要三组指标：

- TGSphere：Precision、Recall、F1、ROC-AUC；
- 进入 RCA 后：conditional HR@1/3/5；
- 全链路：full-pipeline HR@1/3/5。

当前共同范围为 35 个个案，22 个通过检测门控，21 个最终命中，因此条件 HR 为 21/22，全流程 HR 为 21/35 = 0.6。

## 6. 从工件升级为 live backend

正确顺序是：

1. 定义与现有 artifact 完全相同的 backend 输出契约；
2. 在论文原环境中加载预处理和检查点；
3. 先对固定样本比较 live 输出与 artifact；
4. 再接入统一 backend 契约与 LangGraph 节点；
5. 最后测延迟、并发和失败恢复。

不要重写论文核心算法来迎合 Agent 输入，也不要让 Qwen 直接读取模型内部张量或真值。
