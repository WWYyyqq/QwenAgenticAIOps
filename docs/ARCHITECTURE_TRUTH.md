# 架构事实与实现边界

本文只描述当前代码已经实现并验证的内容。它用于避免把离线回放说成在线
推理、把算法模块说成 LLM agent，或把相关性传播矩阵说成严格因果证明。

## 1. 一句话定义

QwenAgenticAIOps 是一个证据约束的多角色 AIOps 编排系统：TGSphere 负责
异常门控，REACR 负责候选根因排序，本地 Qwen 在固定候选和注册证据范围内
作出 Hybrid 决策，确定性策略负责校验、审计和失败关闭。

## 2. 当前真正运行的链路

```text
TGSphere 固定预测产物（无标签导出）
                |
                v
        确定性 anomaly gate
        | 未触发：结束
        | 无 case 身份：记录不支持
        | case_id + timestamp 精确匹配
                v
          D1 Replay 观测摘要
                |
                v
       ThresholdMonitorAgent
       （把已触发案例规范化为 AlertEvent）
                |
                v
          BaselineRCAAgent
                |
                +------> REACRArtifactTool（固定 Top-K）
                |
                +------> 注册的 metric/topology/change evidence tools
                v
           HybridRCAAgent
                |
       Qwen 只能从 REACR Top-K 选择
                |
       确定性保留完整 Top-K + trust gate
                v
          final RCA / human review
```

重要细节：端到端回放中的 `ThresholdMonitorAgent` 不是再次运行 TGSphere。
TGSphere 已经完成异常判断；monitor 只是把通过门控的观测转成统一
`AlertEvent`。D1 Replay 的触发值固定高于阈值，用来进入同一编排状态机。

## 3. 哪些是 live，哪些是 replay

| 组件 | 当前集成执行方式 | 不能声称的内容 |
|---|---|---|
| TGSphere | 固定 `main_TCS_v1` 测试预测产物回放 | 不能说每次端到端命令都重新加载 checkpoint 做前向传播 |
| REACR | 固定 V3 排名产物回放 | 不能说任意新告警都能实时运行 REACR |
| Qwen | 本地 Qwen3-14B-AWQ，通过 vLLM OpenAI-compatible API 实时推理 | 不能说 Qwen 被重新训练或微调 |
| Agent orchestration | LangGraph StateGraph 默认执行，原生 Orchestrator 可回退 | 不能说已经使用 LangGraph Server/Studio 或分布式图运行时 |
| LLM adapter | LangChain ChatOpenAI 默认执行，原生 HTTP 客户端可回退 | 不能说使用了 LangChain AgentExecutor 或让模型自由调用工具 |
| D1 Replay | 从可信数据环境离线构建的无标签观测摘要 | 不能说它等价于完整原始 46×130 张量 |
| remediation | 仅允许输出注册 playbook ID，未执行动作 | 不能说系统已经自动操作 Kubernetes |

因此，当前系统是“真实模型产物 + 真实本地 LLM + 真实编排逻辑”的可复现
integration replay，不是面向实时遥测的生产部署。

## 4. TGSphere 的实际模型结构

固定运行使用 `model_temporal_svdd_3.py` 的增强时序 SVDD：

1. 每个时间步是一张 DGL 动态图，节点携带日志、指标和调用链特征。
2. 日志事件先做 embedding/线性编码；指标和 trace 分别由一维 CNN 编码。
3. 三种模态归一化后拼接成节点表示。
4. GATv2 使用当前时间步的边集合学习空间关系。当前实现没有把数值边权
   传入 GAT，因此不能说 GAT 使用了数值边权。
5. GGNN 使用 GRU 更新节点状态；启用时只有 GGNN 的消息传递读取数值边权。
6. 节点通过全局注意力池化形成每个时间步的图表示。
7. 固定 seed-42 运行关闭跨时间 self-attention，使用 mean temporal pooling。
8. 图表示投影到 SVDD 空间。主分数是到正常中心的距离，并叠加带权的
   metric-local SVDD 距离。
9. 决策阈值固定为训练正常分数的第 80 百分位，不用测试标签选阈值。

该运行是弱监督训练：正常 SVDD 目标与已知异常的对比损失共同使用。不能把
它描述为完全无监督模型。

## 5. REACR 的实际模型结构

固定运行的关键配置是 window size 10、两层加权空间编码、GRU、单头时间
注意力、counterfactual ranker、time-strict case split，且本次运行关闭
modality gate 和 change-point branch。

前向路径为：

1. `DynamicSpatialTemporalBackbone`：每个时间步执行加权邻居聚合，再由 GRU
   和时间注意力生成 `[batch, window, node, hidden]` 状态。
2. `MultiHeadAnomalyHead`：融合重构误差、相邻状态变化和下一状态预测误差，
   得到每个节点每个时间步的异常演化分数。
3. `RunInspiredCausalHead`：将异常序列分解为 trend/seasonal，组合学习的
   source-target attention 与最多三阶 lag affinity，生成传播矩阵。
4. `CausalPropagationRanker`：组合节点均值/峰值 anchor、自身时间 GRU、
   incoming/outgoing 传播、动态图先验、root-victim 角色差以及反事实覆盖率/
   残差，输出最终实体排序。
5. 训练使用 pairwise ranking，并启用 root-symptom、counterfactual、
   event-chain consistency 和 invariance 辅助目标。

这里的 causal matrix 是学习到的“滞后传播证据”，不是通过干预实验得到的
严格结构因果图。项目中的“根因”来自监督排序与传播归纳偏置的组合。

## 6. Qwen 与 multi-agent 的准确含义

系统只部署一份 Qwen 权重。`multi-agent` 指不同职责、状态槽、prompt、schema
和工具权限的角色，而不是多份 LLM：

- monitor agent：确定性地产生告警；
- baseline RCA agent：提供可回退的确定性候选；
- Qwen-only RCA agent：只看遥测，用于消融；
- Hybrid RCA agent：读取注册证据并在 REACR Top-K 内选择；
- orchestrator：控制执行顺序和失败关闭；
- tool registry：校验工具名、参数、超时和返回大小。

TGSphere 与 REACR 是算法后端/工具，不应称为 LLM agent。

## 7. 数据为什么能够连接

两套算法使用同源 AIOps-D1 incident，但预处理完全独立：

- TGSphere：3 个时间步的动态图窗口及日志/指标/trace 编码；
- REACR：10 点 case window、46 实体×130 特征和动态图；
- Qwen：不接收上述 tensor，只接收类型化分数、排名、证据 ID 和 provenance。

`configs/dataset-bridges/aiops-d1.json` 显式声明 `AIOps` 与
`D1_raw_chain` 的关系。跨算法连接只允许同时匹配 `case_id` 和
`case_timestamp`；不能只凭数组下标连接。

## 8. 四个最重要的不变量

1. 标签隔离：运行时产物禁止 `label/root/culprit/failure_type`。
2. 身份对齐：case ID 和 timestamp 必须同时一致。
3. 候选约束：Hybrid 的 selected service 必须来自 REACR Top-K，最终输出
   保留完整去重后的候选池。
4. 权限隔离：Qwen-only 不创建 baseline RCA，也没有 REACR 工具；Hybrid
   只能调用注册的只读 evidence tools。
