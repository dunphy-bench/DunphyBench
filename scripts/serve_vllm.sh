#!/usr/bin/env bash
# One vLLM replica of an open-weight policy (OpenAI-compatible, thinking disabled, prompt embeddings enabled for MeMento).
#   bash scripts/serve_vllm.sh <gpu> [memory share, default 0.45] [port, default 8510 + replica index REPLICA (default 0)]
# Environment:
#   MODEL       default Qwen/Qwen3.8-27B
#   VLLM_PY     python of the vLLM 0.32 env (default: python)
#   MM_LIMIT    images per prompt (default 16; 48 for the long recency windows of the window experiment)
#   EXTRA_ARGS  extra vLLM flags, e.g. '--enable-lora --max-lora-rank 16 --max-loras 2' for the LoRA text writer
#               (then also export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True and load it: scripts/memento_services.sh load-lora)
# MeMento on Gemma-4 / Qwen3-VL needs the small vLLM patch in scripts/patches/.
set -eu
GPU=${1:?usage: serve_vllm.sh <gpu> [share] [port]}
SHARE=${2:-0.45}
PORT=${3:-$((8510 + ${MEMENTO_PORT_OFFSET:-0} + ${REPLICA:-0}))}
MODEL=${MODEL:-Qwen/Qwen3.8-27B}
case $MODEL in   # Gemma 4's tokenizer fills its embedding table: prompt_embeds need an existing unused token (scripts/patches/)
  *gemma-4*) export VLLM_PROMPT_EMBEDS_TOKEN=${VLLM_PROMPT_EMBEDS_TOKEN:-<unused1>} ;;
esac
exec env CUDA_VISIBLE_DEVICES=$GPU ${VLLM_PY:-python} -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name "$MODEL" --host 127.0.0.1 --port "$PORT" --dtype auto \
  --max-model-len 32768 --gpu-memory-utilization "$SHARE" \
  --limit-mm-per-prompt "{\"image\": ${MM_LIMIT:-16}}" --max-num-batched-tokens 32768 --max-num-seqs 256 \
  --default-chat-template-kwargs '{"enable_thinking": false}' --enable-prompt-embeds ${EXTRA_ARGS:-}
