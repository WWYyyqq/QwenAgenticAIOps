# LangGraph 与 LangChain 运行时

## 当前结论

从 v0.5.0 开始，默认运行时使用 LangGraph `StateGraph` 编排现有 Agent，使用
LangChain `ChatOpenAI` 连接本地 vLLM/Qwen。原生 Orchestrator 和原生 HTTP
客户端仍可配置，用于行为对照和故障回退。

这不是把业务逻辑重写成框架代码：`IncidentState`、Agent、ToolRegistry、
TGSphere/REACR adapter、信任策略和评估器继续保持原有边界。

## 状态图

```mermaid
flowchart LR
    START --> Monitor
    Monitor -->|normal| END
    Monitor -->|alert| Primary
    Monitor -->|qwen_only| Hybrid
    Primary -->|missing| Review
    Primary -->|baseline| Finalize
    Primary -->|shadow| Shadow --> Finalize
    Primary -->|hybrid| Hybrid
    Hybrid -->|accepted| Finalize
    Hybrid -->|abstain/error/low trust| Review
    Review --> END
    Finalize --> END
```

实际图由代码编译，可以直接导出，不需要手工维护：

```bash
.venv/bin/python scripts/export_langgraph_mermaid.py --mode hybrid
```

四种模式分别编译所需节点，不会把未启用 Agent 放进执行路径。

## 配置

```dotenv
AIOPS_WORKFLOW_ENGINE=langgraph
AIOPS_LLM_CLIENT=langchain
AIOPS_GRAPH_CHECKPOINTING=true
```

- `workflow_engine=native`：使用原生 Orchestrator；
- `llm_client=native`：使用原生 OpenAI-compatible HTTP 客户端；
- `graph_checkpointing=true`：使用进程内 `InMemorySaver`，thread ID 等于 incident ID。

内存 checkpoint 只适合开发、测试和本地演示，进程退出后不会保留。生产化需要
PostgreSQL 等持久化 checkpointer，并补充数据保留、加密和清理策略。

## LangChain 的使用边界

当前 LangChain 用于：

1. `ChatOpenAI(base_url=本地 vLLM)` 模型抽象；
2. `with_structured_output(..., method="json_schema")` 结构化输出；
3. 异步模型调用、超时与重试。

当前没有使用 LangChain AgentExecutor，也没有把任意工具直接交给模型。
Hybrid Agent 仍先通过自研 `ToolRegistry` 执行白名单只读工具，再把登记后的
Evidence 交给 Qwen。这保留了现有的路径限制、schema 校验和证据引用规则。

## 与 ScholarMind 的相同与不同

相同点：

- 都使用 LangGraph StateGraph 表达节点、状态和条件路由；
- 都使用 LangChain 模型抽象连接 OpenAI-compatible 本地服务；
- 都把一次任务映射为独立 thread/checkpoint 身份。

不同点：

- ScholarMind 有 Supervisor/Researcher 子图；本项目是固定的事故处理状态图；
- ScholarMind 使用 LangGraph Server/Studio；本项目当前嵌入 FastAPI 进程；
- 本项目保留确定性安全门控，不让 LLM 自由决定执行拓扑；
- 当前 checkpoint 是内存级，不是生产持久化。

## 验证范围

自动化测试覆盖：

- baseline 正常与异常分支；
- shadow 不修改权威结果；
- hybrid 经过证据与信任门控；
- qwen_only 不生成 primary RCA；
- incident ID 对应的内存 checkpoint；
- LangChain 结构化输出契约；
- 禁止 LangChain 客户端绕过 ToolRegistry 直接获得工具。

真实本地模型 smoke 也已通过：case 107 经 TGSphere、REACR、LangGraph、
LangChain 和 Qwen 后状态为 `rca_completed`，Top-1 为 `cartservice-0`，系统信任分
为 0.8667，且错误列表为空。

参考官方文档：

- [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangChain ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)
- [LangGraph checkpoint](https://reference.langchain.com/python/langgraph/checkpoints)
