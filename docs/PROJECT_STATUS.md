# QwenAgenticAIOps v0.5.0 项目完成度

## 一句话结论

当前版本已经满足研究型项目的简历、面试讲解和本地演示需求：多 Agent 状态图、
本地 Qwen、TGSphere/REACR 真实模型产物、标签隔离、端到端评估和失败关闭都能用
代码与工件自证；它仍不是生产实时自治运维系统。

## 当前完成度

| 维度 | 判断 | 已完成 | 仍缺少 |
|---|---:|---|---|
| 多 Agent 角色与状态流转 | 90% | 5 个 Agent 类；单次 2–3 个角色；四种运行模式 | 分布式 Agent 服务 |
| LangGraph 编排 | 85% | StateGraph、条件边、人工复核、内存 checkpoint、图导出 | 持久化 checkpointer、LangGraph Server/Studio |
| LangChain 集成 | 80% | ChatOpenAI、本地 vLLM、JSON Schema、异步调用 | LangSmith 生产追踪；当前不需要 AgentExecutor |
| 本地 Qwen | 90% | Qwen3-14B-AWQ、vLLM、Shadow/Hybrid live smoke | 负载与长期稳定性测试 |
| TGSphere | 70% | 真实模型固定预测工件、异常指标、门控 | 原始窗口 live inference backend |
| REACR | 70% | 真实模型固定 Top-K、实体映射、RCA 指标 | 任意新告警 live inference backend |
| 端到端研究链路 | 85% | TGSphere → REACR → LangGraph → LangChain → Qwen | 多随机种子和 live 算法重跑 |
| 安全与可审计性 | 85% | 标签隔离、allowed root、证据 ID、信任门控、审计 | 认证授权、长期审计存储、数据脱敏 |
| 生产化 | 25% | FastAPI、本地双服务 | Kafka、真实 telemetry、HA、审批和执行器 |

这里的百分比是工程成熟度判断，不是论文指标，也不应放进简历作为量化成果。

## 已验证事实

- 代码版本：v0.5.0；
- 编排：LangGraph 默认，原生 Orchestrator 可回退；
- LLM 客户端：LangChain 默认，原生 HTTP 客户端可回退；
- Agent 类：5 个；每种模式实际运行 2–3 个；
- 自动化验收：50 tests + Ruff；
- TGSphere：104 个固定测试窗口；
- REACR/D1 Replay：105 个固定 case；
- 共同端到端范围：35 个异常 case，其中 22 个被 TGSphere 触发；
- 当前记录的 TGSphere F1：0.6355；
- 当前记录的 full-pipeline HR@1/3/5：0.6000；
- v0.5 框架复验：case 107 状态 `rca_completed`、Top-1 `cartservice-0`、trust 0.8667、errors 为空。

完整 105-case RCA 指标和 35-case 端到端指标来自框架迁移前已固定的实验记录；
v0.5 没有伪造一次全量重跑，而是用单元/行为等价测试加 case 107 真实链路证明
LangGraph/LangChain 迁移没有改变核心安全语义。

## 面试时可以说

> 我基于 LangGraph 构建了中心编排的多 Agent AIOps 状态图，用 LangChain
> ChatOpenAI 对接本地 Qwen3-14B-AWQ。TGSphere 做异常门控，REACR 提供根因
> Top-K，Qwen 在注册证据和信任策略约束下完成选择与解释。两个论文模型保持
> 各自预处理，通过 case ID、时间戳和类型化结果契约连接。

还可以说：

- “LangGraph 和原生 Orchestrator 可以独立切换做行为对照。”
- “LangChain 只负责模型适配和结构化输出，工具仍经过受限 ToolRegistry。”
- “当前算法是固定真实模型工件回放，Qwen 是实时本地推理。”
- “系统能建议白名单 playbook，但不能执行修复。”

## 面试时不能说

- 不能说 TGSphere/REACR 每次请求都在线加载 checkpoint；
- 不能说系统已经接入线上 Prometheus、Kafka、Neo4j 或 Kubernetes；
- 不能说使用了 LangGraph Server/Studio 或生产持久化 checkpoint；
- 不能说使用 LangChain AgentExecutor 让 Qwen 自主循环调用工具；
- 不能说 Qwen 替代了 REACR 或发现了严格因果图；
- 不能把离线 HR/F1 描述为线上 MTTR 收益。

## 后续优先级

1. TGSphere live inference backend 与固定工件逐窗等价；
2. REACR live inference backend 与固定 Top-K 逐案等价；
3. SQLite/PostgreSQL checkpoint 与人工复核恢复；
4. 真实指标、日志、trace、拓扑和变更 connector；
5. remediation proposal、人工审批、dry-run 和可回滚执行；
6. 最后再考虑 Kafka、HA 和生产部署。
