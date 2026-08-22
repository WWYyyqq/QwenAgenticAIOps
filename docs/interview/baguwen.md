# 八股文：QwenAgenticAIOps 核心知识点

> 按面试追问概率整理。项目事实与通用知识分开，避免把理论方案说成当前实现。

## 一、多 Agent 与编排

### 1. 什么是 Agent？

Agent 是能够接收状态、根据目标作出决策、调用受限工具并更新状态的执行单元。
LLM 不是 Agent 的必要条件：本项目的 Monitor 和 Baseline RCA 都是确定性 Agent。

### 2. 本项目为什么算多 Agent？

因为 Monitor、Baseline RCA、Shadow RCA、Hybrid RCA 和 Qwen-only RCA 有独立
职责、状态槽、工具权限与审计身份，并由 LangGraph Orchestrator 组合成不同工作流。
多 Agent 不等于多份大模型。

### 3. Orchestrator 与 Choreography 的区别？

| 维度 | Orchestrator | Choreography |
|---|---|---|
| 控制 | 中心节点决定顺序 | 各 Agent 根据事件自行响应 |
| 调试 | 流程集中、容易复现 | 需要分布式追踪 |
| 单点 | 有 | 较弱 |
| 灵活性 | 受状态机约束 | 更自由 |
| 本项目 | 当前采用 | 尚未采用 |

### 4. 状态机和线性 Pipeline 有什么区别？

线性 Pipeline 固定执行每一步；状态机可以根据告警是否生成、Qwen 是否弃权、
trust 是否达标等条件分支。当前用 LangGraph `StateGraph` 和 conditional edges
实现，并以 incident ID 使用 `InMemorySaver`；它不是生产持久化存储。

### 5. Agent 间如何通信？

当前是进程内共享 `IncidentState`，由 LangGraph 节点顺序调用。并未使用 Kafka。
未来拆成微服务时可把类型化事件放入消息总线，但需要补充幂等、重试和状态恢复。

## 二、LLM Agent

### 6. Tool Calling 的价值是什么？

让 LLM 不直接访问任意系统，而是从声明过名称、参数 schema 和权限的工具读取
事实。本项目工具都是只读 EvidenceTool，并有超时、返回大小和错误隔离。

当前 LangChain 用于 `ChatOpenAI(base_url=本地 vLLM)` 和结构化输出；工具仍经
自研 ToolRegistry 执行，没有采用允许模型自由循环的 AgentExecutor。

### 7. 什么是结构化输出？

模型响应必须满足预先定义的 JSON Schema。Pydantic 将响应校验为
`QwenRCADecision`，未知字段、缺失字段、非法 selected index 或错误类型都会
失败，而不是继续解析自然语言。

### 8. ReAct 与本项目有什么关系？

ReAct 是 Reasoning + Acting + Observation 的循环。本项目采用受限版本：Agent
按固定工具集合收集 evidence，再进行一次结构化决策；没有无限工具循环。

### 9. Prompt Injection 如何防？

遥测文本应视为不可信数据。关键控制不能只写在 prompt：工具白名单、schema、
候选集合、证据 ID、playbook allowlist 和 trust gate 都由代码验证。当前日志
connector 尚未接入，因此还需未来增加内容长度和指令隔离测试。

### 10. 为什么 Qwen 的 confidence 不能直接当信任分？

模型自报置信度未校准，容易过度自信。本项目的系统 trust 由算法一致性、证据
覆盖、时间一致性、拓扑有效性和历史先验等确定性因素计算。

### 11. Shadow、Hybrid、Qwen-only 有什么区别？

- Shadow：Qwen 只能旁路输出，不能修改 final RCA。
- Hybrid：Qwen 使用 baseline、REACR 和注册证据，结果经过 trust gate。
- Qwen-only：仅用遥测做消融，baseline/REACR 从构造与工具层同时移除。

## 三、本地 Qwen 与推理服务

### 12. 为什么使用 vLLM？

vLLM 提供 OpenAI-compatible API、连续批处理和高效 KV cache 管理。项目通过
HTTP client 与模型服务解耦，不把 transformers 权重直接加载进 API 进程。

### 13. 什么是 AWQ？

AWQ 是面向权重的低比特量化方法，通过保护重要权重降低量化误差。当前使用
Qwen3-14B-AWQ，主要价值是减少显存占用；项目没有自行进行 AWQ 量化或微调。

### 14. 为什么只部署一份 Qwen？

不同 Agent 的差异来自 prompt、schema、工具和权限，不必复制模型权重。共享
服务降低显存和运维成本，同时保留角色隔离。

### 15. Qwen 服务不可用怎么办？

启动前 health check；请求有 timeout 和 retry。Shadow 失败不影响 baseline；
Hybrid 失败或无 final result 时进入人工复核；不会自动放宽 schema。

## 四、异常检测与 TGSphere

### 16. SVDD 的基本思想？

学习正常样本在表示空间中的紧凑中心，测试表示距离中心越远越异常。本运行还
加入 metric-local 距离和弱监督对比损失。

### 17. TGSphere 的输入是什么？

每个样本是 3 个时间步的 DGL 动态图序列，节点包含日志、指标和 trace 特征。
这与 REACR 的 10 点 case window 不相同。

### 18. CNN 在 TGSphere 中做什么？

指标和 trace 分别通过一维 CNN、BatchNorm、ReLU、Dropout 与池化提取局部
时序模式；日志通过事件 embedding 或连续 Hawkes 特征投影后编码。

### 19. GAT 和 GGNN 分别做什么？

GATv2 使用当前时间步的边集合做空间注意力；GGNN 聚合邻居消息并用 GRU 更新
状态，可跨时间传递上一状态。当前实现只有 GGNN 读取数值边权，GAT 没有。

### 20. 动态图是什么意思？

不同时间步的节点关系可以变化，模型逐步处理每张图，而不是把整个窗口压成一张
固定邻接矩阵。动态拓扑能表达调用链或依赖强度随时间改变。

### 21. 阈值如何选择？

固定 seed-42 运行使用训练正常分数的第 80 百分位。测试标签只在训练、模型
选择和阈值固定后用于最终评价，避免 test-label tuning。

### 22. TGSphere 是无监督吗？

本次运行不是完全无监督，而是弱监督：SVDD 正常中心目标结合已知异常的对比
损失。面试时应说“weakly supervised temporal SVDD”。

### 23. Precision、Recall、F1 如何计算？

`Precision=TP/(TP+FP)`，表示报出的异常有多少是真的；
`Recall=TP/(TP+FN)`，表示真实异常找到多少；
`F1=2PR/(P+R)`，平衡 Precision 和 Recall。

### 24. ROC-AUC 表示什么？

随机取一个正样本和负样本，正样本分数更高的概率。它评价排序能力，不等价于
固定阈值下的 F1。

## 五、根因定位与 REACR

### 25. REACR 的主干是什么？

加权动态图空间编码 → GRU/时间注意力 → 节点异常演化 → lag-aware 传播矩阵
→ counterfactual ranker。

### 26. 异常头有哪些分支？

重构误差、相邻状态变化和下一状态预测误差。代码支持 change-point 分支，但
当前固定运行关闭该分支。

### 27. trend/seasonal 分解的作用？

移动平均得到 trend，原序列减 trend 得到 seasonal。传播头将两者编码为 source
表示，降低长期趋势和短期波动混在一起造成的误判。

### 28. lag affinity 是什么？

计算不同节点异常序列在多个时间滞后下的相似传播强度，并用可学习 lag weight
聚合。当前最大 lag 为 3。

### 29. causal matrix 是严格因果图吗？

不是。它组合学习 attention 和滞后 affinity，是传播证据和归纳偏置，没有
随机干预或可识别性证明。准确说法是 lag-aware causal propagation evidence。

### 30. counterfactual ranker 的思想？

如果某节点是根因，它较早的异常信号应能通过传播矩阵覆盖下游异常；移除或减弱
该 source 会增加解释残差。ranker 用 coverage/residual 修正单纯高异常分数。

### 31. 为什么用 pairwise ranking loss？

目标不是分类每个节点，而是让正根因实体的分数高于负实体。pairwise margin
直接优化相对顺序，更符合 HR@K 指标。

### 32. HR@K 和 MRR 是什么？

HR@K 表示真实根因是否出现在前 K；MRR 是首个真实根因排名倒数的平均值。
缺失预测和弃权在统一 evaluator 中按失败计入。

## 六、数据契约与防泄漏

### 33. 为什么不能让两个算法共享最终 tensor？

二者窗口、实体、特征和图构造不同。强行共享 tensor 会产生维度看似兼容、
语义却错误的问题。项目只在结果层连接。

### 34. Dataset Bridge 解决什么问题？

显式声明 `AIOps` 与 `D1_raw_chain` 是同源 incident 的不同处理链，并规定只能
用 `case_id + case_timestamp` 对齐，避免按 CSV 行号或数组下标误配。

### 35. Provenance 包含什么？

算法版本、数据集、产物范围、运行配置哈希、预测哈希、checkpoint 哈希和可选
实体映射哈希，用于重现和检测产物漂移。

### 36. 如何保证标签不进入 Qwen？

运行时导出和 adapter 不保留标签；TGSphere adapter 递归拒绝标签/根因字段；
REACR adapter 只解析 TopN 与 case 身份；evaluator 是唯一读取标签的边界。

### 37. Artifact replay 和 live inference 的区别？

Replay 读取训练模型已经生成并固定哈希的预测，适合验证编排和比较算法；live
backend 对新输入执行预处理和 checkpoint 前向传播。当前 TGSphere/REACR 是
replay，Qwen 是 live。

## 七、Python 工程

### 38. Pydantic 有什么作用？

提供运行时类型校验、未知字段拒绝、JSON Schema 和序列化。它是 Agent、工具、
API 与 artifact 的统一契约层。

### 39. asyncio 的价值？

Qwen HTTP 调用和工具查询主要是 I/O，async 可避免阻塞线程。Tool Registry 用
`asyncio.wait_for` 实现超时边界。

### 40. 为什么工具异常不能直接抛到整个服务？

adapter 失败应被分类为 failed/timeout/rejected 并写入 audit，工作流再决定回退
或人工复核。否则一个外部数据源会拖垮整个 incident。

### 41. 如何测试 LLM Agent？

大部分单元测试使用 fake structured LLM，固定响应以测试 schema、候选约束、
证据引用和状态不变量；真实 vLLM 用少量 live smoke 验收，避免测试不稳定。

## 八、系统设计扩展题

### 42. 如果未来引入 Kafka，需要解决什么？

事件 schema 版本、incident key 分区、至少一次投递下的幂等、offset 提交、
重试/DLQ、状态持久化和乱序处理。当前项目没有 Kafka，不能说这些已实现。

### 43. 如何支持高可用 Orchestrator？

将 IncidentState 持久化，使用租约/分布式锁保证同一 incident 单写，多实例从
检查点恢复；Qwen 和算法后端独立扩容。当前仍是单进程。

### 44. 为什么暂不自动执行修复？

错误 RCA 的代价可能大于不修复。应先实现 proposal、dry-run、风险策略、审批、
幂等与回滚，再逐级开放低风险动作。

### 45. 当前项目最诚实的短板是什么？

两个研究算法尚未以 live backend 接入，真实外部 telemetry connector 和执行闭环
也未完成。当前强项是算法产物、实时 Qwen 和编排安全边界已经真实跑通。
