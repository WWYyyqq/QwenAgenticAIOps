# 05｜本地部署与验收

当前部署目标是单机 WSL 研究环境：AIOps API 与本地 vLLM 分进程运行，算法通过受控工件接入。

## 1. 进程结构

```text
Windows / WSL host
├─ vLLM: Qwen3-14B-AWQ, [::1]:8002
├─ FastAPI: QwenAgenticAIOps, 127.0.0.1:8000
└─ artifacts/: D1 Replay、TGSphere、预测与审计记录
```

这不是集群部署，也没有 Kafka、Neo4j 或 Kubernetes 自动修复控制器。

## 2. 配置环境

```bash
cp .env.example .env
```

关键配置：

```dotenv
AIOPS_AGENT_MODE=hybrid
AIOPS_WORKFLOW_ENGINE=langgraph
AIOPS_LLM_CLIENT=langchain
AIOPS_GRAPH_CHECKPOINTING=true
AIOPS_QWEN_BASE_URL=http://[::1]:8002/v1
AIOPS_QWEN_MODEL=qwen3-14b-local
AIOPS_QWEN_TEMPERATURE=0
AIOPS_REACR_ENABLED=true
AIOPS_REACR_RUN_DIR=/home/wyq111/shiyan/DeepHunt/res/reacr_rca_current_full_d1_time_strict
AIOPS_REACR_ALLOWED_ROOT=/home/wyq111/shiyan/DeepHunt/res
AIOPS_REACR_ENTITY_MAPPING_PATH=configs/entity-mappings/aiops-d1.json
AIOPS_REACR_TOP_K=5
```

`.env` 不应提交。生产环境还应使用专门的密钥管理与权限系统。

## 3. 启动 Qwen

```bash
./scripts/start_local_qwen.sh
```

默认启动参数包括 AWQ、FP16、16K 上下文、0.90 GPU 内存利用率和关闭 thinking。脚本会为临时文件及 vLLM 缓存创建项目内目录。

如果显存不足，优先降低 `--gpu-memory-utilization` 或最大上下文；修改脚本前先记录实际硬件与错误，不要用虚假的性能数据补文档。

## 4. 启动 API

```bash
.venv/bin/uvicorn qwen_agentic_aiops.api.main:app --host 127.0.0.1 --port 8000
```

健康检查：

```bash
curl http://127.0.0.1:8000/health
```

注意：该接口会返回 agent mode、workflow engine 和 LLM client，但仍只证明 API
存活。完整依赖应运行 `scripts/validate_system_contracts.py --check-qwen`。

## 5. 上线前验收顺序

```bash
.venv/bin/ruff check .
.venv/bin/pytest -q
```

然后依次执行：

1. Qwen health；
2. 系统契约 preflight；
3. 单个已知 case；
4. 小批量带审计回放；
5. 完整共同范围评估；
6. 核对预测、审计、错误和拒答记录。

验收不能只看最终 HR，还要确认检测 F1、共同范围分母、标签隔离和 evidence_refs。

## 6. 故障排查

### Qwen 连接失败

检查 8002 是否监听、模型服务名是否为 `qwen3-14b-local`，以及 IPv6 `[::1]` 是否与启动 host 一致。

### LangGraph checkpoint 不见了

当前使用 `InMemorySaver`，只在 API 进程生命周期内有效。它适合开发验收，不是
数据库持久化；重启后消失是预期行为。

### REACR 配置报错

`AIOPS_REACR_ENABLED=true` 时，run dir、allowed root 和 mapping 三项必须同时存在；run dir 必须位于 allowed root 内。

### 个案不匹配

检查 dataset bridge 中的 sample ID、case_id 和时间戳。不要关闭严格校验来“跑通”，否则评估可能拼接了不同故障。

### Qwen 返回但没有最终 RCA

查看 audit 和 errors，常见原因是 JSON 不合法、引用不存在、候选未知或信任分不足。转人工是设计结果，不一定是程序故障。

## 7. 当前部署边界

面试中可以说“完成本地双服务部署和真实 Qwen 端到端回放”，不能说“完成生产微服务集群部署”“实现自动扩缩容”或“已经自动修复线上故障”。
