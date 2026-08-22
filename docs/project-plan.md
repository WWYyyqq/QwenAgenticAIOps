# QwenAgenticAIOps 项目计划

## 1. 项目定位

目标不是复制 `multi-agent-aiops` 的所有基础设施，而是在已有 ScholarMind 本地
Qwen、TGSphere 异常检测和 REACR 根因定位基础上，建立一个真实可运行、数据
边界明确、可以逐步生产化的 Agentic AIOps 平台。

## 2. 已完成阶段

### Phase 0：确定性基线与状态模型

- `MetricObservation/AlertEvent/Evidence/IncidentState/RCAResult`；
- Monitor 与 Baseline RCA Agent；
- 中心化 Orchestrator；
- LangGraph StateGraph、conditional edges 与本地开发 checkpoint；
- 无 GPU 单元测试。

状态：完成。

### Phase 1：本地 Qwen 决策层

- 复用 ScholarMind 的 Qwen3-14B-AWQ；
- vLLM OpenAI-compatible 服务；
- LangChain ChatOpenAI 本地模型适配；
- JSON Schema 结构化输出；
- timeout/retry/health check；
- Shadow、Hybrid 和 Qwen-only 模式。

状态：完成。

### Phase 2：REACR 独立适配

- 固定预测产物、checkpoint、配置和映射哈希；
- label-free `RCAAlgorithmResult`；
- Top-K 实体映射；
- Hybrid v3 完整保留 REACR Top-K；
- RCA HR@K/MRR evaluator。

状态：完成 artifact backend；live backend 未完成。

### Phase 3：TGSphere 独立适配

- `main_TCS_v1` 固定运行产物导出；
- label-free `AnomalyAlgorithmResult`；
- 正常/异常窗口 Precision、Recall、F1、ROC-AUC 和 delay proxy；
- TGSphere → REACR → Qwen Hybrid 门控回放。

状态：完成 artifact backend；live backend 未完成。

### Phase 4：逻辑加固

- `AIOps → D1_raw_chain` 显式 dataset bridge；
- `case_id + case_timestamp` 双键对齐；
- Qwen-only 彻底跳过 baseline/REACR；
- preflight 验证哈希、映射、公共范围与 Qwen health；
- 50 项测试和真实案例验收；
- LangGraph/LangChain 默认运行时及原生双后端对照；
- 架构事实与面试文档。

状态：完成。

## 3. 下一阶段开发顺序

### Phase 5：TGSphere live inference backend

目标：输入一个符合 TGSphere 原始规范的窗口，加载固定 checkpoint 并产生与
artifact backend 相同的 `AnomalyAlgorithmResult`。

验收门：

1. live 与 artifact 对同一 104 个测试窗口的 score/prediction 一致；
2. 独立进程运行，主项目无需直接依赖 DGL；
3. 请求包含数据版本、窗口身份和模型哈希；
4. 超时、模型缺失和维度错误 fail closed。

### Phase 6：REACR live inference backend

目标：输入 REACR 原始 case window，加载 checkpoint 并返回 Top-K。

验收门：

1. case 105–209 与固定 artifact 的排序一致；
2. 不读取 `label_nodes`；
3. 实体映射与图节点版本固定；
4. 明确处理真实告警没有官方 case ID 的问题。

### Phase 7：真实证据 connector

按顺序增加 metric、trace、log、topology、change connector。每个 connector
先实现只读接口、schema、timeout、大小限制和 mock test，再接外部平台。

### Phase 8：Remediation proposal

Qwen 只能生成注册 playbook ID 与类型化参数。确定性 policy 校验服务范围、
风险等级和审批要求。默认只 dry-run，不执行。

### Phase 9：生产化

- 状态持久化与幂等；
- 队列/背压/重试；
- Agent 与 Qwen 服务可观测性；
- 权限、Secret、审计存储；
- 容器部署与恢复演练。

## 4. 优先级原则

1. 先证明数据和身份正确，再优化模型指标；
2. 先做一个真实 backend，再做更多 Agent；
3. 先只读，再允许建议，最后才考虑执行；
4. 先单案例可解释，再做批量吞吐；
5. 所有文档用“已实现/回放/规划”三种词区分状态。

## 5. 当前可演示闭环

```text
固定 TGSphere anomaly artifact
  → dataset bridge
  → deterministic gate
  → D1 Replay evidence
  → Monitor Agent
  → Baseline RCA Agent
  → REACR Top-5 tool
  → local Qwen Hybrid Agent
  → trust gate
  → final RCA + audit
```

案例 `AIOps-case-0107-1651728277` 已完成真实 Qwen 验收，最终状态
`rca_completed`，审计同时包含 TGSphere、D1 Replay、monitor、baseline 和
REACR 证据。

更详细的长期版本门见 [ROADMAP.md](ROADMAP.md)。
