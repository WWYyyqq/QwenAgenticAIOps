# 03｜Agent 与 Orchestrator 设计

本项目是多 Agent，默认采用 LangGraph `StateGraph` 显式中心编排，而不是让多个
大模型自由聊天。原生 Orchestrator 保留为对照后端。

## 1. Agent 的判断标准

一个组件被称为 Agent，需要同时具有：

- 明确角色和目标；
- 约束后的输入与状态；
- 可执行的状态转换或工具选择；
- 清晰权限与失败策略；
- 可测试的输出契约。

因此 ThresholdMonitorAgent 是确定性 Agent；TGSphere 当前只是算法后端。是否使用 LLM 不是判断 Agent 的必要条件。

## 2. 当前角色

| 角色 | 主要职责 | 是否调用 Qwen | 权威性 |
|---|---|---:|---|
| ThresholdMonitorAgent | 产生或抑制告警 | 否 | 异常门控 |
| BaselineRCAAgent | 生成可复现主 RCA | 否 | baseline/shadow 的权威结果 |
| QwenShadowRCAAgent | 影子诊断 | 是 | 不可修改最终结果 |
| HybridRCAAgent | 查询证据、重排、信任判断 | 是 | 策略通过后可形成最终结果 |
| QwenOnlyRCAAgent | 遥测证据上的 LLM 消融 | 是 | 无可信结果则人工复核 |

## 3. 共享状态

Agent 通过 `IncidentState` 协作，而不是互传随意文本。关键字段包括：

- observation 与 dataset_context；
- alert；
- evidence；
- primary_rca、shadow_rca、hybrid_rca、final_rca；
- decision_trust_score 与 factors；
- audits 和 errors。

Pydantic 设置 `extra="forbid"`，未定义字段不能悄悄混入状态。

## 4. 四条执行路径

```text
baseline:  monitor → baseline RCA → final
shadow:    monitor → baseline RCA → Qwen shadow（final 仍是 baseline）
hybrid:    monitor → baseline RCA → tools/REACR → Qwen → trust policy → final/review
qwen_only: monitor → telemetry tools → Qwen → final/review
```

Shadow 与 Hybrid 不能同时装配。qwen_only 不创建 BaselineRCAAgent，防止消融实验暗中看到基线结果。

这些路径分别编译成 LangGraph 节点和 conditional edges。查看真实编译图：

```bash
.venv/bin/python scripts/export_langgraph_mermaid.py --mode hybrid
```

## 5. 工具不是 Agent

工具提供有限能力，例如读取指标证据、基线候选、拓扑、变更或 REACR 排名。工具不自行决定下一步，也不修改工作流，因此属于 Agent 的受限能力层。

注册表只暴露允许调用的工具。算法证据返回后会被包装为不可混淆的 Evidence；Qwen 的最终候选必须引用有效 ID。

## 6. 失败不是异常情况

可信 Agent 需要设计失败路径：

- 无告警：正常提前返回；
- Qwen 超时或格式错：Shadow 保留主结果，Hybrid 转人工；
- 证据引用无效：拒绝结果；
- REACR case/时间/实体不匹配：适配器失败；
- 信任分不足：`needs_human_review`。

这些路径比“模型总能回答”更接近真实系统设计。

## 7. 新增角色的步骤

1. 明确角色是否真的需要成为 Agent；
2. 继承 `BaseAgent` 并实现异步 `handle`；
3. 写明允许读取和修改的状态字段；
4. 在 factory 中按模式显式装配；
5. 在 LangGraph 中定义节点、条件边和状态不变量；
6. 测试成功、退化、越权和重复执行。

不要把每个 Python 类或模型都命名为 Agent。角色边界清晰比数量多更重要。
