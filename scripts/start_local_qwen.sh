#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
workspace_root="$(cd -- "${project_root}/../.." && pwd)"
vllm_bin="${AIOPS_VLLM_BIN:-${workspace_root}/ScholarMind/services/local-llm/.venv/bin/vllm}"
model_dir="${AIOPS_QWEN_MODEL_DIR:-/mnt/d/ScholarMindLocalLLM/models/Qwen3-14B-AWQ-modelscope}"
host="${AIOPS_QWEN_HOST:-::1}"
port="${AIOPS_QWEN_PORT:-8002}"

if [[ ! -x "${vllm_bin}" ]]; then
  echo "vLLM executable is missing: ${vllm_bin}" >&2
  exit 1
fi
if [[ ! -f "${model_dir}/config.json" ]]; then
  echo "Qwen model is missing: ${model_dir}" >&2
  exit 1
fi

mkdir -p "${project_root}/.cache/vllm" "${project_root}/.runtime/tmp"
chmod 700 "${project_root}/.runtime/tmp"

export TMPDIR="${project_root}/.runtime/tmp"
export VLLM_CACHE_ROOT="${project_root}/.cache/vllm"
export FLASHINFER_WORKSPACE_BASE="${project_root}/.cache"
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost,::1"
export no_proxy="${no_proxy:+${no_proxy},}127.0.0.1,localhost,::1"

exec "${vllm_bin}" serve "${model_dir}" \
  --served-model-name qwen3-14b-local \
  --host "${host}" \
  --port "${port}" \
  --dtype half \
  --quantization awq \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
