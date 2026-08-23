# QwenAgenticAIOps 架构设计文档

## 1. 系统概述

QwenAgenticAIOps 是一个面向 AIOps 研究复现和算法组合的证据约束多 Agent
系统。它不把异常检测、根因定位和大模型强行融合成一个网络，而是保留
TGSphere、REACR 和 Qwen 各自的输入边界，通过类型化结果契约连接。

系统的核心目标是：

- 算法输入保持独立，避免不同预处理之间的张量误用；
- Qwen 只基于注册证据和固定候选进行决策；
- 标签只能进入离线 evaluator；
- 任一组件失败时明确拒绝、弃权或转人工，而不是伪造结果；
- 所有结果带模型版本、产物哈希、证据 ID 和审计记录。

## 2. 是否属于多 Agent 协同

属于，但准确类别是“中心编排的角色型多 Agent 工作流”。

当前 Agent 包括：

| Agent | 类型 | 职责 |
|---|---|---|
| `ThresholdMonitorAgent` | 确定性 | 把异常观测规范化为 `AlertEvent` |
| `BaselineRCAAgent` | 确定性 | 生成可复现的回退根因候选 |
| `QwenShadowRCAAgent` | LLM | 旁路分析，不得修改最终结果 |
| `HybridRCAAgent` | LLM + 策略 | 收集工具证据，在 REACR Top-K 内选择并解释 |
| `QwenOnlyRCAAgent` | LLM 消融 | 只读遥测证据，不能访问 baseline 或 REACR |

默认由 LangGraph `StateGraph` 控制执行顺序，`IncidentState` 是共享但受 schema
约束的领域状态。原生 `Orchestrator` 仍保留为行为对照和回退实现。
Agent 之间不自由聊天，也不是多个 Qwen 实例。TGSphere 与 REACR 是算法后端，
不是 Agent。

## 3. 架构全景

```mermaid
flowchart TB
    subgraph Offline[独立算法环境]
        TGTrain[TGSphere main_TCS_v1\n独立预处理/训练]
        RETrain[REACR V3\n独立预处理/训练]
        TGTrain --> TGArtifact[无标签 TGSphere 预测产物]
        RETrain --> REArtifact[无标签 REACR Top-K 产物]
    end

    subgraph Runtime[QwenAgenticAIOps Runtime]
        Graph[LangGraph StateGraph\nconditional edges + checkpoint]
        Bridge[Dataset Bridge\ncase_id + timestamp]
        Gate[Deterministic Anomaly Gate]
        Replay[D1 Replay Evidence]
        Monitor[Monitor Agent]
        Baseline[Baseline RCA Agent]
        Tools[Read-only Tool Registry]
        Hybrid[Hybrid RCA Agent]
        Trust[Trust Policy]
        Audit[Audit Records]
    end

    subgraph Model[Local Model Service]
        Qwen[Qwen3-14B-AWQ\nvLLM :8002]
    end

    TGArtifact --> Bridge --> Gate
    Gate -->|detected + aligned| Replay --> Graph --> Monitor --> Baseline --> Hybrid
    REArtifact --> Tools --> Hybrid
    Hybrid <--> Qwen
    Hybrid --> Trust --> Audit
```

## 4. 运行模式

| 模式 | 执行路径 | 最终权威 |
|---|---|---|
| `baseline` | monitor → baseline | deterministic baseline |
| `shadow` | monitor → baseline → Qwen shadow | baseline；Qwen 只审计 |
| `hybrid` | monitor → baseline → REACR/tools → Qwen → trust | 通过门控的 Hybrid，否则人工 |
| `qwen_only` | monitor → Qwen-only | Qwen 消融结果，不用于生产默认 |

Shadow 和 Hybrid 互斥。Qwen-only 模式不构造 `primary_rca`，工具注册表也拒绝
`get_baseline_rca` 与 `run_reacr`。

## 5. 一次端到端故障处理的数据流

1. TGSphere 固定预测产物返回 `sample_id/score/detected/window`。
2. Dataset bridge 验证 `AIOps` 与 `D1_raw_chain` 是声明过的同源数据链。
3. Gate 检查 `detected`、`case_id` 和 `case_timestamp`。
4. 未检测到异常时结束；无 case 身份或身份不匹配时 fail closed。
5. D1 Replay 为匹配案例构造无标签观测和多模态偏差摘要。
6. Monitor Agent 生成统一 `AlertEvent`。
7. Baseline RCA Agent 生成回退结果。
8. Hybrid Agent 通过 Tool Registry 读取 baseline、REACR、指标和可选拓扑/变更证据。
9. Qwen 返回符合 JSON Schema 的候选、证据引用和 playbook ID。
10. 系统验证 selected service 属于 REACR Top-K，并确定性保留全部 Top-K。
11. Trust Policy 计算系统信任分；低于阈值或弃权时进入人工复核。
12. 所有工具、模型、延迟、证据和状态写入审计记录。

## 6. 核心契约

### 6.1 事件与状态

- `MetricObservation`：服务、指标、值、阈值、时间与标签。
- `AlertEvent`：规范化告警及其证据 ID。
- `Evidence`：不可变事实，包含 source、kind、summary、payload。
- `IncidentState`：贯穿工作流的唯一状态，分别保存 primary/shadow/hybrid/final RCA。

### 6.2 算法结果

- `AnomalyAlgorithmResult`：TGSphere 分数、检测结果、窗口和 provenance。
- `RCAAlgorithmResult`：REACR 排名、原生实体、映射实体和 provenance。
- `AlgorithmProvenance`：算法版本、数据集、配置/预测/checkpoint/映射哈希。

### 6.3 LLM 输出

Qwen 输出经过 Pydantic/JSON Schema 校验。候选实体、证据引用、selected index、
弃权原因和 playbook ID 都必须满足白名单或已注册集合。

## 7. 为什么采用中心化 LangGraph Orchestrator

相较去中心化 choreography，本项目更关心可验证的顺序与边界：

| 维度 | 中心 Orchestrator | 去中心化 Agent 群 |
|---|---|---|
| 执行顺序 | 明确、可测试 | 依赖消息和 Agent 自决策 |
| 状态调试 | 一个 `IncidentState` | 需要分布式追踪 |
| 权限控制 | 构造时注入工具 | 容易产生权限扩散 |
| 失败关闭 | 统一策略 | 各 Agent 需自行协调 |
| 当前研究复现 | 更合适 | 复杂度没有必要 |

缺点是当前 Orchestrator 仍是单进程中心点。v0.5 已加入按 incident ID 区分的
`InMemorySaver` checkpoint，但它只用于开发和测试，尚无跨进程持久化与高可用。

LangChain 当前负责通过 `ChatOpenAI` 连接本地 vLLM 和 JSON Schema 结构化输出；
工具仍由受限 `ToolRegistry` 执行，并未采用允许模型任意循环的 AgentExecutor。

## 8. 安全与正确性设计

### 标签隔离

运行时适配器拒绝 `label`、`label_nodes`、`root`、`culprit`、
`failure_type` 等字段。只有 `evaluation/` 和评估脚本读取答案。

### 路径与产物安全

所有适配器要求 `allowed_root`，并校验固定文件、内容哈希、数据集名称、case
时间戳和实体映射。路径逃逸、产物缺失或哈希不一致直接失败。

### Qwen 边界

- 只调用显式注册的只读工具；
- 工具参数由 schema 校验；
- 工具有超时与返回大小限制；
- Hybrid selected candidate 必须引用 REACR evidence；
- Qwen 不能执行 shell、Kubernetes、数据库或网络修复命令。

## 9. 当前真实部署拓扑

```text
WSL / Linux
├── QwenAgenticAIOps Python process
│   ├── FastAPI（可选，默认 8000）
│   ├── LangGraph StateGraph / native Orchestrator fallback
│   ├── LangChain ChatOpenAI / native HTTP fallback
│   ├── Agents / ToolRegistry / Trust Policy
│   └── fixed artifact adapters
└── vLLM OpenAI-compatible server
    └── Qwen3-14B-AWQ（IPv6 loopback :8002）
```

当前没有 Kafka、Neo4j、Prometheus live connector 或 Kubernetes actuator。

## 10. 代码映射

| 架构概念 | 代码位置 |
|---|---|
| LangGraph Orchestrator | `src/qwen_agentic_aiops/core/langgraph_workflow.py` |
| Native Orchestrator fallback | `src/qwen_agentic_aiops/core/orchestrator.py` |
| Workflow/LLM factory | `src/qwen_agentic_aiops/factory.py` |
| LangChain Qwen client | `src/qwen_agentic_aiops/llm/langchain_client.py` |
| Agent | `src/qwen_agentic_aiops/agents/` |
| 事件和状态 | `src/qwen_agentic_aiops/models/events.py` |
| Pipeline gate | `src/qwen_agentic_aiops/models/pipeline.py` |
| Tool Registry | `src/qwen_agentic_aiops/tools/registry.py` |
| REACR adapter | `src/qwen_agentic_aiops/integrations/reacr.py` |
| TGSphere adapter | `src/qwen_agentic_aiops/integrations/tgsphere.py` |
| Dataset bridge | `src/qwen_agentic_aiops/integrations/dataset_bridge.py` |
| Trust Policy | `src/qwen_agentic_aiops/policies/hybrid_trust.py` |
| Qwen client/schema | `src/qwen_agentic_aiops/llm/` |
| Graph Mermaid exporter | `scripts/export_langgraph_mermaid.py` |

## 11. 尚未实现

- TGSphere 从原始任意窗口加载 checkpoint 的 live backend；
- REACR 面向无官方 case ID 告警的 live backend；
- Kafka/消息队列和分布式状态持久化；
- LangGraph Server/Studio 与持久化生产 checkpointer；
- 日志、trace、拓扑与变更平台的真实在线 connector；
- playbook 参数规划、审批和执行；
- Kubernetes 高可用生产部署。

这些内容只能作为路线图，不能在面试中描述为已完成。
