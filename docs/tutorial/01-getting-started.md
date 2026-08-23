# 01｜快速开始

本教程先跑不依赖 GPU 的确定性链路，再连接本地 Qwen。建议在 WSL Ubuntu 中执行。

## 1. 创建环境

```bash
cd "/home/wyq111/shiyan/Multi-Agent AIOps/QwenAgenticAIOps"
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

项目要求 Python 3.11 或更高版本。安装完成后执行：

```bash
.venv/bin/ruff check .
.venv/bin/pytest -q
```

测试通过说明 Agent 状态、工具、算法适配、数据桥和评估器的基本契约成立，但不等于外部 Qwen 服务已经可用。

默认配置使用 LangGraph + LangChain。需要与旧运行时对照时设置：

```bash
export AIOPS_WORKFLOW_ENGINE=native
export AIOPS_LLM_CLIENT=native
```

## 2. 跑 baseline

```bash
export AIOPS_AGENT_MODE=baseline
.venv/bin/python -m qwen_agentic_aiops.demo
```

baseline 不访问 Qwen。执行顺序是：

```text
MetricObservation → ThresholdMonitorAgent → BaselineRCAAgent → final_rca
```

若观测值没有越过阈值，监控 Agent 不创建告警，后续 RCA 不执行。

## 3. 启动 API

```bash
.venv/bin/uvicorn qwen_agentic_aiops.api.main:app --host 127.0.0.1 --port 8000
```

另一个终端检查：

```bash
curl http://127.0.0.1:8000/health
```

事件入口为：

- `POST /api/v1/incidents`：普通标准化指标观测；
- `POST /api/v1/incidents/dataset`：带标签隔离数据集上下文的观测。

API 进程启动时读取环境变量并构建一次配置好的 workflow；默认是 LangGraph，
也可以选择原生 Orchestrator。修改模式或引擎后需要重启 API。

## 4. 连接本地 Qwen

项目复用 ScholarMind 的 vLLM 环境和 Qwen3-14B-AWQ 权重，不复制模型：

```bash
./scripts/start_local_qwen.sh
```

默认监听 `[::1]:8002`。另一个终端执行：

```bash
export AIOPS_AGENT_MODE=shadow
.venv/bin/python scripts/live_qwen_smoke.py --mode shadow
```

再验证 Hybrid：

```bash
.venv/bin/python scripts/live_qwen_smoke.py --mode hybrid
```

如果本机路径不同，覆盖 `AIOPS_VLLM_BIN`、`AIOPS_QWEN_MODEL_DIR`、`AIOPS_QWEN_HOST` 或 `AIOPS_QWEN_PORT`。

## 5. 四种模式

| 模式 | 确定性主 RCA | Qwen | 最终结果 |
|---|---:|---:|---|
| baseline | 是 | 否 | 基线 |
| shadow | 是 | 是 | 基线，Qwen 只记录影子结果 |
| hybrid | 是 | 是 | 信任策略通过后的混合结果 |
| qwen_only | 否 | 是 | Qwen 结果或人工复核 |

下一篇介绍为什么算法输入可以不同，以及系统如何隔离真值标签。
