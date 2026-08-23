# STAR 法则：QwenAgenticAIOps 项目话术

> 所有数字来自当前仓库验收，不使用虚构上线数据。

## 2–3 分钟版本

### S — 情景

“我的异常检测和根因定位工作都使用 AIOps-D1，但两套模型的预处理、时间窗口
和输入张量不同。同时我之前已经在 ScholarMind 中部署了本地 Qwen。我希望
把三者组合成一个可以真实演示的 AIOps Agent 系统，又不能因为强行拼接模型
破坏论文算法的逻辑。”

### T — 任务

“我的任务是复现 multi-agent AIOps 的编排思想，在保留 TGSphere 和 REACR
独立算法边界的前提下，引入本地 Qwen 做证据约束决策，并保证标签隔离、案例
对齐、失败关闭和完整审计。”

### A — 行动

“我做了四层设计：

第一层是统一状态和 Agent 编排。我定义了 observation、alert、evidence、RCA
和 IncidentState，由 LangGraph StateGraph 串联 Monitor、Baseline RCA、Hybrid
RCA、人工复核和完成节点，并保留原生 Orchestrator 做行为对照。

第二层是算法适配。我没有共享两个模型的 tensor，而是分别导出无标签
AnomalyAlgorithmResult 和 RCAAlgorithmResult，并记录配置、checkpoint、预测
和实体映射的哈希。

第三层是身份和安全约束。我增加了 AIOps 到 D1_raw_chain 的 dataset bridge，
只有 case ID 和 timestamp 同时一致才允许进入 RCA。Qwen 只能读取注册工具，
Hybrid 只能从 REACR Top-K 选根因，系统再确定性保留完整 Top-K。

第四层是消融和验收。我实现 baseline、shadow、hybrid、qwen_only 四种模式。
Qwen-only 从构造层跳过 baseline，也没有 REACR 工具；运行时 adapter 拒绝标签
字段；preflight 检查产物哈希、实体映射、公共 case 和本地模型 health。”

### R — 结果

“当前 104 个 TGSphere 测试窗口、105 个 REACR case 和 35 个公共 case 已完成
契约校验，时间戳冲突为 0。v0.4 固定端到端实验中，22 个公共范围异常触发了
本地 Qwen，全部完成 Hybrid RCA，没有失败或弃权。升级 v0.5 后又用 50 项
自动化测试和 case 107 的 LangGraph + LangChain 真实链路做迁移复验。”

## 1 分钟版本

“这是一个 LangGraph Orchestrator 驱动的多 Agent AIOps 项目。TGSphere 做异常门控，
REACR 提供根因 Top-K，本地 Qwen 在注册证据和固定候选内做 Hybrid 决策。
我没有合并两套模型的输入，而是通过类型化结果和 case ID、timestamp 连接，
本地 Qwen 由 LangChain 连接，并用 artifact 哈希、标签隔离、tool allowlist 和
trust gate 保证正确性。当前
TGSphere/REACR 是真实模型产物回放，Qwen 是 vLLM 实时推理。历史固定实验的
22 个触发案例已经跑通；v0.5 的 50 项测试和 case 107 真实链路也已通过。”

## 30 秒版本

“我把 TGSphere 异常检测、REACR 根因排序和本地 Qwen 组合成了一个证据约束
多 Agent 工作流。算法预处理互相独立，只通过 case 身份和类型化结果连接。
Qwen 不能跳出 REACR Top-K，所有标签只在离线评估中读取。系统已经完成固定
产物到真实本地 Qwen 的端到端回放和审计。”

## 典型追问

### 最大难点是什么？

“不是模型性能，而是数据语义对齐。两个算法虽然来自同一数据集，但窗口和
特征不同。我通过 dataset bridge 和双键身份对齐解决，没有用数组下标连接。”

### 你个人做了什么？

“我负责架构边界、Agent 状态模型、Qwen 接入、算法 adapter、标签隔离、
Top-K 融合、trust policy、评估脚本、真实回放和文档验收。”

### 如果重做会先做什么？

“会更早定义 artifact/live backend 的统一接口和 dataset bridge，先用同一批
样本做一致性测试，再写 Agent prompt。这样能避免把数据问题误判为模型问题。”

### 下一步是什么？

“先实现 TGSphere checkpoint live backend，并证明它和当前 artifact 对同一
104 个窗口输出一致；然后用同样方式做 REACR live backend。”
