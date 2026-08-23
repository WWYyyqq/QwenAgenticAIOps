# QwenAgenticAIOps 文档中心

本目录参考 [`multi-agent-aiops/docs`](https://github.com/bcefghj/multi-agent-aiops/tree/main/docs)
的信息架构组织，但所有技术描述均以 QwenAgenticAIOps 当前代码和真实验收结果
为准，不继承源项目中尚未实现的 Kafka、Neo4j、自动修复或生产指标。

## 推荐阅读路线

### 快速了解项目

1. [架构设计](architecture.md)：系统边界、Agent 协作、数据流与安全设计。
2. [项目完成度](PROJECT_STATUS.md)：面试成熟度、已验证事实和不能夸大的边界。
3. [架构事实](ARCHITECTURE_TRUTH.md)：哪些是 live，哪些是 artifact replay。
4. [LangGraph/LangChain 运行时](LANGGRAPH_RUNTIME.md)：状态图、checkpoint 与框架边界。
5. [v0.5 发布说明](V0_5_RELEASE_NOTES.md)：升级动机、代理故障与真实验收。
6. [逻辑验收](LOGIC_ACCEPTANCE.md)：当前真正跑通了什么。
7. [项目计划](project-plan.md)：完成情况和下一步开发顺序。

### 面试准备

- [高频面试 Q&A](interview/interview-qa.md)
- [核心八股](interview/baguwen.md)
- [STAR 项目话术](interview/star-method.md)
- [简历模板](interview/resume-template.md)
- [事实核对版面试指南](INTERVIEW_GUIDE.md)

### 从零理解与运行

1. [快速开始](tutorial/01-getting-started.md)
2. [数据、产物与标签隔离](tutorial/02-data-contracts.md)
3. [Agent 与 Orchestrator 设计](tutorial/03-agent-design.md)
4. [TGSphere、REACR 与 Qwen 集成](tutorial/04-algorithm-integration.md)
5. [本地部署与验收](tutorial/05-deploy.md)

### 实验记录

- [D1 RCA Replay](D1_REPLAY_EXPERIMENT.md)
- [TGSphere → REACR → Qwen 端到端实验](TGSPHERE_E2E_EXPERIMENT.md)
- [长期路线图](ROADMAP.md)

## 当前项目的准确定位

QwenAgenticAIOps 是 LangGraph Orchestrator 驱动的角色型多 Agent AIOps 系统。
它已经实现多 Agent 顺序协作、结构化状态传递、只读工具、算法证据、Qwen
结构化决策、信任门控和审计，但尚未实现生产事件总线、自动修复执行以及
TGSphere/REACR 面向任意原始遥测窗口的 live inference backend。

当前执行事实：

| 组件 | 状态 |
|---|---|
| TGSphere | 真实训练模型的固定预测产物回放 |
| REACR | 真实训练模型的固定排名产物回放 |
| Qwen3-14B-AWQ | 本地 vLLM 实时推理 |
| LangGraph/Agent/Trust/Audit | 当前代码实时执行；原生 Orchestrator 可回退 |
| 自动修复 | 未执行，只允许建议注册 playbook ID |

当前框架验收为 Ruff 与 50 项自动化测试全部通过；迁移后的真实复验案例为
`AIOps-case-0107-1651728277`，最终状态 `rca_completed`、Top-1
`cartservice-0`、trust `0.8667`、`errors=[]`。104/105/35 个样本的聚合结果是
v0.4 固定实验记录，不能表述成 v0.5 已重新完成全量推理。

## 文档维护规则

新增能力只有同时满足以下条件后才能写成“已实现”：

1. 代码存在且能从仓库入口调用；
2. 有测试或机器可读 preflight；
3. 至少执行过一次真实链路；
4. 文档明确运行方式和失败边界；
5. 不以未来规划或 mock 结果替代当前事实。
