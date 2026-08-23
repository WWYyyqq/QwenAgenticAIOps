# 面试说明与常见追问

## 30 秒介绍

“我没有把异常检测、根因定位和大模型强行训练成一个网络，而是保留两篇工作
各自的数据预处理与模型。TGSphere 输出异常分数和门控结果，REACR 输出固定
实体候选排序，本地 Qwen 在注册证据和 REACR Top-K 内进行解释与重排。编排器
使用 LangGraph StateGraph 表达条件路由，LangChain ChatOpenAI 连接本地 vLLM，
系统负责身份对齐、schema 校验、trust gate、审计和失败关闭。当前版本完成的是
可复现 artifact replay；Qwen 是实时本地推理，两个算法使用真实固定产物。”

## 你必须能画出的数据流

```text
同一个 AIOps-D1
  ├─ TGSphere 独立预处理 → anomaly score/detected ─┐
  └─ REACR 独立预处理   → ranked root causes ──────┤
                                                     v
case_id + case_timestamp bridge → evidence registry → Qwen Hybrid
                                                     |
                                          schema + Top-K + trust 校验
                                                     v
                                                 final RCA
```

实际运行时在 evidence registry 与 Qwen Hybrid 之间由 LangGraph 节点和条件边
控制，并通过 LangChain 发起结构化本地模型调用。

## 高频问题

### 1. 为什么不直接把两个模型接成一个神经网络？

因为输入张量语义不一致。TGSphere 使用自己的 3-step 多模态动态图，REACR
使用 10 点 case window 和另一套实体特征。如果共享 tensor，会破坏论文算法
的可复现性并产生隐式预处理错误。系统只在结果层通过 case 身份和类型化契约
连接。

### 2. Qwen 是否替代了 REACR？

Hybrid 模式没有。REACR 决定候选池，Qwen 只能从候选池中选择并解释，系统
再保留完整 Top-K。只有 `qwen_only` 消融不使用 REACR，而且 orchestrator 在
该模式下连 baseline 都不会运行。

### 3. 为什么还需要大模型？

不是为了替代数值模型，而是为了在多来源证据之间执行结构化决策：引用证据、
解释冲突、选择受限 playbook，并在证据不足时 abstain。实体排名仍有确定性
算法锚点。

### 4. 这算多智能体吗？

算角色型多智能体工作流，但不是多个大模型实例。代码中有 5 个 Agent 类：
Monitor、Baseline RCA、Qwen Shadow、Hybrid 和 Qwen-only；单次模式实际运行
2–3 个。LangGraph Orchestrator 负责调度，但它不计入 Agent 数量。共用一份
Qwen 权重，通过 prompt/schema/tool registry 保持角色隔离。

### 5. 如何避免标签泄漏？

TGSphere 原始研究 CSV 含测试标签，但 exporter 只生成 sample ID、窗口、分数、
预测和 provenance。运行时适配器递归拒绝标签/根因字段。REACR runtime 只读
Top-N 列，`label_nodes` 只由离线 evaluator 读取。D1 Replay 同样拒绝标签字段。

### 6. 为什么两个数据集名字不同还能对齐？

`AIOps` 和 `D1_raw_chain` 是两条处理链对同源 AIOps-D1 的命名，不代表输入
张量相同。显式 dataset bridge 声明二者关系，实际连接必须同时匹配 case ID
和故障时间戳。preflight 验证当前有 35 个公共测试案例且时间戳零冲突。

### 7. TGSphere 的核心是什么？

日志/指标/trace 分别编码后进行节点级融合；GAT 学动态图边集合，GGNN 用 GRU
建模状态并可使用数值边权；图级时间表示进入 SVDD，异常分数是到正常中心的
距离加 metric-local 距离，阈值来自训练正常分数。

### 8. GAT 是否使用边权？

本版本 GATv2 只使用边集合，没有传数值 edge feature。数值边权由 GGNN 消息
传递使用。这是容易被追问的实现细节，不能答反。

### 9. REACR 的核心是什么？

动态加权图编码 + GRU/时间注意力得到节点状态；重构、变化、预测三类误差形成
异常演化；trend/seasonal 和 lag affinity 形成传播矩阵；counterfactual ranker
结合自身异常、入/出传播、图先验、root-victim 差和反事实覆盖率得到排序。

### 10. 你证明了严格因果关系吗？

没有。传播矩阵是监督学习与滞后相关归纳偏置得到的可解释传播证据。根因定位
由排序标签监督。更准确的表述是 lag-aware causal propagation ranking，而不是
已经通过真实干预识别出结构因果图。

### 11. 当前是否真正跑通？

是。历史实验中 104 个 TGSphere 固定测试预测进入门控；22 个公共范围触发案例
调用本地 Qwen 并全部完成 Hybrid RCA。v0.5 又用 50 项测试覆盖四种 LangGraph
模式，并真实复验 case 107 的 TGSphere → REACR → LangGraph → LangChain → Qwen
链路，得到 `rca_completed`、Top-1 `cartservice-0`、trust 0.8667、errors 为空。

### 12. 当前是否是生产实时系统？

不是。TGSphere 和 REACR 当前集成的是固定预测 artifact replay，Qwen 是实时
服务。下一步生产化需要给两个算法实现面向任意遥测窗口的 live inference
backend，并处理没有官方 case ID 的真实告警。

### 13. 为什么正常误报不运行 REACR？

当前 REACR 适配器绑定官方 case-indexed 产物。正常误报没有 case identity，
因此确定性门控记录 `trigger_without_case`，不会伪造 case 或错误读取某行排名。
这体现了 fail-closed，而不是忽略问题。

### 14. HR@1、HR@3、HR@5 为什么相同？

Hybrid v3 已输出五个候选。在当前触发子集里，21 个案例 rank 1 命中；case 193
的真实 frontend 不在 Top-5，所以三个指标恰好相等。不是候选被截断。

### 15. LangGraph 和 LangChain 分别做什么？

LangGraph 负责状态图、节点、条件边、人工复核路由和开发 checkpoint；LangChain
负责用 `ChatOpenAI` 连接本地 vLLM，以及 JSON Schema 结构化输出。业务状态、
算法 adapter、ToolRegistry 和 trust policy 仍由项目自己定义。

### 16. 与 ScholarMind 的架构是否一样？

基础技术栈相似，都使用 LangGraph 和 LangChain，也都连接本地模型。但
ScholarMind 是 Supervisor/Researcher 研究子图并使用 LangGraph Server/Studio；
本项目是固定事故处理状态图，当前嵌入 FastAPI，checkpoint 只在内存中。

### 17. 为什么不用 LangChain AgentExecutor？

本项目的关键是确定性安全边界。Hybrid Agent 先通过自研 ToolRegistry 执行
白名单只读工具，再把证据交给 Qwen；如果允许模型自由循环选工具，会弱化
路径、参数和证据引用约束。

## 不要使用的表述

- “TGSphere、REACR 和 Qwen 端到端联合训练。”——没有联合训练。
- “Qwen 自己从原始指标里找到了根因。”——Hybrid 受到 REACR 候选约束。
- “每次命令都会实时跑两个深度模型。”——当前两个算法是 artifact replay。
- “GAT 使用数值边权。”——当前 GAT 没有；GGNN 有。
- “REACR 发现了真实因果图。”——它学习的是滞后传播证据。
- “多 agent 就是部署了多个 Qwen。”——当前共享一份模型权重。
- “Orchestrator 也是第六个 Agent。”——它是编排基础设施，不计入 5 个 Agent。
- “已经使用 LangGraph Server/Studio。”——当前是嵌入 FastAPI 的 StateGraph。
- “LangChain 让 Qwen 自主调用任意工具。”——工具仍经过受限 ToolRegistry。
- “系统已经自动修复故障。”——当前没有执行 remediation。

## 一键自证命令

先启动本地 Qwen，再运行：

```bash
export AIOPS_WORKFLOW_ENGINE=langgraph
export AIOPS_LLM_CLIENT=langchain

.venv/bin/python scripts/validate_system_contracts.py \
  --tgsphere-artifact artifacts/tgsphere/aiops-d1-seed42 \
  --tgsphere-allowed-root artifacts \
  --d1-manifest artifacts/datasets/d1-replay-v1.json \
  --d1-allowed-root artifacts \
  --reacr-run-dir /path/to/reacr/run \
  --reacr-allowed-root /path/to/reacr/results \
  --reacr-mapping configs/entity-mappings/aiops-d1.json \
  --check-qwen
```

只有所有哈希、dataset bridge、case/timestamp、Top-K 映射和 Qwen health 都
通过时，报告才会输出 `status: pass`。

需要在面试前快速演示一次真实 Qwen 决策时，可在端到端命令后追加：

```bash
--sample-id AIOps-case-0107-1651728277
```

该样本会依次通过 TGSphere 产物、dataset bridge、D1 Replay、REACR Top-5、
LangGraph、LangChain、本地 Qwen 和 trust gate，而不是使用 fake LLM。当前记录的
v0.5 结果为 Top-1 `cartservice-0`、trust 0.8667、errors 为空。
