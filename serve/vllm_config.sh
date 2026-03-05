#!/usr/bin/env bash
# ============================================================
# QuantServe-8G | vLLM Multi-LoRA Serving Script
# ============================================================
# Launches a vLLM OpenAI-compatible API server that serves
# both the base 4-bit Llama-3.1-8B model AND the fine-tuned
# LoRA adapter simultaneously from a single GPU footprint.
#
# Usage:
#   chmod +x serve/vllm_config.sh
#   ./serve/vllm_config.sh
#
# The server will be available at http://localhost:8000
# ============================================================

set -euo pipefail

#  Configuration 
MODEL_NAME="unsloth/Meta-Llama-3.1-8B-bnb-4bit"
LORA_ADAPTER_PATH="./models/fine_tuned_lora"
LORA_MODULE_NAME="fine_tuned"

HOST="0.0.0.0"
PORT=8000
MAX_MODEL_LEN=128
MAX_LORA_RANK=16
GPU_MEMORY_UTILIZATION=0.86
MAX_NUM_SEQS=1
MAX_NUM_BATCHED_TOKENS=128

#  Pre-flight checks 
if ! command -v vllm &> /dev/null; then
    echo "  vllm CLI not found. Install with: pip install vllm"
    exit 1
fi

if [ ! -d "${LORA_ADAPTER_PATH}" ]; then
    echo "  LoRA adapter directory not found at ${LORA_ADAPTER_PATH}"
    echo "   Run training first:  python core/training_script.py"
    echo "   Starting base model only "
    LORA_FLAGS=""
else
    LORA_FLAGS="--enable-lora \
        --lora-modules ${LORA_MODULE_NAME}=${LORA_ADAPTER_PATH} \
        --max-lora-rank ${MAX_LORA_RANK}"
fi

#  Launch 
echo "  Starting QuantServe-8G vLLM server "
echo "    Model       : ${MODEL_NAME}"
echo "    LoRA Module : ${LORA_MODULE_NAME}  ${LORA_ADAPTER_PATH}"
echo "    Endpoint    : http://${HOST}:${PORT}"
echo "    Max Seq Len : ${MAX_MODEL_LEN}"
echo "    GPU Util    : ${GPU_MEMORY_UTILIZATION}"
echo ""

# shellcheck disable=SC2086
vllm serve "${MODEL_NAME}" \
    ${LORA_FLAGS} \
    --host "${HOST}" \
    --port "${PORT}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
    --swap-space 0 \
    --kv-cache-dtype fp8 \
    --enforce-eager
