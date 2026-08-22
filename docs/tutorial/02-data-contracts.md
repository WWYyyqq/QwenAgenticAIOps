# 02｜数据、产物与标签隔离

TGSphere 和 REACR 虽然都基于 AIOps D1，但它们的预处理、窗口和模型张量不同。项目不强制共享模型输入，而是通过结果契约对齐同一逻辑个案。

## 1. 三层数据边界

```text
原始/论文数据层
  ├─ TGSphere preprocessing → 图时序异常检测输入
  └─ REACR preprocessing    → 空间时序 RCA 输入
                 ↓
算法适配层：标签隔离 prediction artifact
                 ↓
Agent 层：Observation + DatasetCaseContext + Evidence
                 ↓
离线评估层：唯一允许读取 ground truth 的边界
```

这意味着两个模型的输入不需要变成一种格式。真正需要统一的是：

- 数据集身份；
- 样本或 case 身份；
- 时间戳；
- 服务/节点实体语义；
- 工件协议与版本。

## 2. 运行时核心契约

`MetricObservation` 表示 Agent 可理解的标准观测，包含 service、metric、value、threshold、timestamp 和 labels。

`DatasetCaseContext` 只包含：

```text
dataset + case_id + case_timestamp
```

它有意不包含 `label_nodes`。算法输出先转换成 `Evidence`，Qwen 只能引用已经登记的 `evidence_id`。

## 3. D1 Replay Manifest

Manifest 将可信 DeepHunt D1 样本转换为紧凑运行时记录。构建命令示例：

```bash
/path/to/DeepHunt/DeepHunt-env/bin/python scripts/build_d1_replay_manifest.py \
  --trusted-root /path/to/DeepHunt \
  --samples /path/to/DeepHunt/data/D1/D1/samples/test_samples.pkl \
  --node-hash /path/to/DeepHunt/data/D1/D1/graphs_info/node_hash.pkl \
  --case-index /path/to/reacr/run/eval_predictions.csv \
  --output artifacts/datasets/d1-replay-v1.json
```

构建器只从 case index 读取身份字段，不把真值写入运行时 Manifest。

## 4. Dataset Bridge

配置 `configs/dataset-bridges/aiops-d1.json` 描述 D1 Replay、TGSphere 和 REACR 的身份对应。端到端命令会检查共同 case、时间戳和协议，不能只因为它们都叫 D1 就默认可拼接。

实体名由 `configs/entity-mappings/aiops-d1.json` 映射。未知实体、映射哈希变化或时间戳漂移都会快速失败。

## 5. 为什么固定预测工件是合理的

当前 TGSphere/REACR 工件来自真实训练模型，不是手写 mock。固定工件有三个目的：

1. 将论文模型环境与 Agent 环境解耦；
2. 保证相同预测可重复回放；
3. 明确证明标签没有进入运行时决策。

但它也有边界：当前回放命令没有为每个事件重新执行两个论文模型，所以不能称为“在线算法推理”。

## 6. 离线评估边界

异常评估读取 TGSphere 预测与标签，计算 Precision、Recall、F1、ROC-AUC。RCA 评估读取各组标签隔离预测与 `label_nodes`，计算 HR@K。

```bash
.venv/bin/python scripts/evaluate_rca_predictions.py \
  --ground-truth-csv /path/to/reacr/run/eval_predictions.csv \
  --entity-mapping configs/entity-mappings/aiops-d1.json \
  --predictions baseline=artifacts/evaluation/baseline.jsonl \
  --predictions reacr=artifacts/evaluation/reacr.jsonl \
  --predictions hybrid=artifacts/evaluation/hybrid.jsonl
```

只有这个 evaluator 可以读取真值；若未来新增评估器，也必须维持相同边界。
