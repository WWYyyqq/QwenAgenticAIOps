# v0.5.0 发布说明：LangGraph 与 LangChain 运行时

## 为什么升级

v0.4 已经跑通 TGSphere、REACR 和本地 Qwen，但 Agent 顺序由自研 Python
Orchestrator 控制。它逻辑正确、依赖少，却缺少标准状态图、条件边、checkpoint
和接近 ScholarMind 的框架表达。v0.5 的目标是提升架构可解释性和可扩展性，
而不是改变论文算法或追求新的指标。

## 实现内容

### LangGraph

- 用 `StateGraph` 表达 monitor、primary RCA、shadow、hybrid、human review 和
  finalize 节点；
- 用 conditional edges 表达无告警结束、主 RCA 缺失、Qwen 弃权和低信任分支；
- 四种模式只编译自己需要的节点；
- incident ID 作为 thread ID，使用 `InMemorySaver` 保存开发期 checkpoint；
- 可以从编译对象导出真实 Mermaid 图。

### LangChain

- 用 `ChatOpenAI` 的自定义 `base_url` 连接 `[::1]:8002/v1` 的本地 vLLM；
- 用 `with_structured_output` 保持 `QwenRCADecision` Pydantic 契约；
- 保留超时、重试、温度 0 和 1024 token 上限；
- 不使用 AgentExecutor，工具仍由 ToolRegistry 先执行，再把 Evidence 交给模型。

### 兼容与回退

```dotenv
AIOPS_WORKFLOW_ENGINE=langgraph  # native 可回退
AIOPS_LLM_CLIENT=langchain      # native 可回退
AIOPS_GRAPH_CHECKPOINTING=true
```

两个开关可以独立组合，使问题能够被定位为编排层、模型适配层或业务 Agent 层。

## 实际遇到的问题

第一次在线 LangChain smoke 返回 HTTP 502，但 vLLM 没收到 POST。排查发现 WSL
设置了小写 `http_proxy`，而 `no_proxy` 没包含 IPv6 `::1`。原生客户端显式禁用
代理，所以旧链路不受影响。最终为 LangChain 注入
`httpx.AsyncClient(trust_env=False)`，确保本地模型请求不经过系统代理。

这个问题说明框架迁移不能只跑 mock：网络、代理和 SDK 默认行为必须通过真实
本地模型链路验证。

## 验收结果

- Ruff 通过；
- 50 项自动化测试通过；
- baseline 正常/异常路由通过；
- shadow 保持 primary RCA 权威性；
- hybrid 经过证据与 trust gate；
- qwen_only 不生成 primary RCA；
- incident checkpoint 可查询；
- LangChain 无法绕过 ToolRegistry 获得任意工具；
- Hybrid 和 Shadow 真实本地 Qwen smoke 通过；
- case 107 完整链路通过，Top-1 `cartservice-0`，trust 0.8667，errors 为空。

## 没有改变的内容

- TGSphere、REACR 的论文预处理和模型结构；
- fixed artifact replay 的真实性边界；
- Dataset Bridge 与标签隔离；
- Evidence ID、Top-K、playbook allowlist 和 trust policy；
- Qwen 不执行 remediation 的安全约束。

## 下一版本

v0.6 优先实现 TGSphere live inference backend，并要求它对相同 104 个窗口与
固定 artifact 的 score/prediction 等价。LangGraph Server/Studio、持久化
checkpoint 和生产基础设施不应抢在算法 live backend 之前。
