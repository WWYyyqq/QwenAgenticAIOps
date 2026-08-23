# 简历模板：QwenAgenticAIOps

> 选择与你实际求职方向一致的版本。不要写“生产上线”“自动修复覆盖率”或
> 虚构 MTTR；当前项目定位是研究算法集成与可复现 Agentic AIOps 平台。

## 模板一：LLM Agent / AI 工程方向

```text
QwenAgenticAIOps：本地大模型驱动的多 Agent 智能运维平台
技术栈：Python / LangGraph / LangChain / FastAPI / Pydantic / vLLM / Qwen3 / DGL

• 使用 LangGraph StateGraph 设计中心编排的多 Agent 工作流，按 baseline、
  shadow、hybrid、qwen-only 四种模式组合 Monitor/RCA Agent，并以结构化
  IncidentState 管理证据、决策、信任分和审计状态

• 使用 LangChain ChatOpenAI 对接本地 vLLM，并保留原生 Orchestrator/HTTP
  客户端作为行为对照与故障回退

• 复用本地 Qwen3-14B-AWQ，基于 OpenAI-compatible API 与 JSON Schema 实现
  结构化 RCA 决策；通过工具白名单、证据 ID、候选约束和 trust gate 防止幻觉
  实体与越权工具调用

• 将 TGSphere 异常检测与 REACR 根因定位封装为独立、无标签泄漏的算法产物
  adapter，使用 case_id + timestamp dataset bridge 连接不同预处理链，并记录
  checkpoint/config/prediction/entity mapping 哈希

• 完成 104 个异常检测窗口、105 个 RCA case 的契约验收和历史固定实验中的
  22 次本地 Qwen Hybrid 决策；构建 50 项测试覆盖标签隔离、Top-K 保留、
  Qwen-only 权限隔离与门控语义，并用 case 107 复验 v0.5 真实链路
```

## 模板二：AIOps / 算法工程方向

```text
QwenAgenticAIOps：多模态异常检测与根因定位 Agent 平台
技术栈：Python / PyTorch / DGL / TGSphere / REACR / Qwen3 / vLLM

• 集成 TGSphere 时序 SVDD 异常检测链，保留日志、指标、trace 独立编码、
  GAT/GGNN 动态图建模与训练正常分位数阈值，建立 Precision/Recall/F1/AUC
  离线评估边界

• 集成 REACR 动态时空根因定位链，保留节点异常演化、lag-aware 传播矩阵与
  counterfactual ranking，导出可审计实体 Top-K 并统一评估 HR@1/3/5 和 MRR

• 避免两套模型因窗口与张量语义不同而强耦合，通过 typed result contract 与
  dataset bridge 实现同源 AIOps-D1 incident 对齐，公共 35 个 case 时间戳冲突为 0

• 使用本地 Qwen 对 REACR Top-K 进行证据约束选择和解释，系统确定性保留完整
  候选池并在低信任时 fail closed，完成端到端可复现回放
```

## 模板三：Python 后端 / 平台工程方向

```text
QwenAgenticAIOps：可审计的 Agentic AIOps 编排平台
技术栈：Python 3.11 / LangGraph / LangChain / FastAPI / Pydantic v2 / pytest / Ruff

• 基于抽象 BaseAgent 和 LangGraph conditional edges 构建条件工作流，隔离
  primary、shadow、hybrid 和 final 状态，确保旁路 Agent 不得修改权威结果

• 设计 schema 驱动的 EvidenceTool Registry，支持工具注册、参数校验、超时、
  返回大小限制、错误分类和审计记录，实现外部算法故障与主流程隔离

• 设计固定产物 adapter 的 allowed-root、内容哈希、数据集版本、时间戳和实体
  映射校验，并提供统一 preflight 输出机器可读系统契约报告

• 建立自动化测试与真实本地模型 smoke 双层验证，50 项回归测试全部通过，
  单案例链路可从异常门控运行到 Qwen Hybrid final RCA
```

## 面试时的真实性边界

可以说：

- “真实运行了 TGSphere/REACR 固定产物与本地 Qwen 的集成回放。”
- “所有 Agent、工具、schema、trust 和 audit 都由当前代码执行。”
- “下一步正在做研究模型的 live inference backend。”

不要说：

- “已经接入线上 Prometheus/Kafka/Kubernetes。”
- “系统自动执行了故障修复。”
- “TGSphere、REACR 和 Qwen 联合训练。”
- “Qwen 独立发现了 Hybrid 根因。”
- “项目已在公司生产环境降低 MTTR。”
