#!/usr/bin/env bash
# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0

# GPU_IDS=0 serve/serve.sh
# MODEL=/path/to/model ./serve.sh
# ls .cache/                                              # a vllm/ folder should appear after the first start
# curl -X POST "http://127.0.0.1:8000/sleep?level=1"
# curl http://127.0.0.1:8000/is_sleeping
# curl -X POST http://127.0.0.1:8000/wake_up

set -euo pipefail
cd "$(dirname "$0")/.."

name=${NAME:-gemma4-31B-it} gpus=${GPU_IDS:-0} port=${PORT:-8000} image=${IMAGE:-vllm/vllm-openai:v0.32.0} hub=${HF_HUB:-/sadata/nikkothari/cache/hf/hub}

# An HF cache repo folder holds config.json under snapshots/<revision>/, not at its root
model=$(realpath "${MODEL:-$hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475}")

if [[ $(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null) == true ]]; then
  echo "$name is already running; leaving it alone (docker rm -f $name to replace it)"
  exit 0
fi
docker rm -f "$name" > /dev/null 2>&1 || true

# On Hopper, vLLM runs every prompt with an image on Triton attention by default. FlashAttention 4 also handles
# Gemma 4's bidirectional image mask: same answers, 25% faster prefill with 4 photos.
docker run -d --name ${name} --gpus "\"device=${gpus}\"" \
    --restart unless-stopped \
    -e VLLM_SERVER_DEV_MODE=1 \
    -v "${hub}:${hub}:ro" \
    -v "${model}:${model}:ro" \
    -v /sadata/nikkothari/labs/kai-scheduler-lab/.cache:/root/.cache \
    -p ${port}:8000 \
    --ipc=host \
    -e HF_HUB_OFFLINE=1 \
    -e HF_HUB_CACHE="${hub}" \
    --entrypoint vllm ${image} \
    serve "$model" \
    --host 0.0.0.0 \
    --port 8000 \
    --enable-sleep-mode \
    --tensor-parallel-size 1 \
    --attention-backend FLASH_ATTN \
    "$@" > /dev/null

echo "Starting $model in container $name on GPU $gpus"

until curl -fs "http://127.0.0.1:$port/v1/models" > /dev/null; do
  if [[ $(docker inspect -f '{{.State.Running}} {{.RestartCount}}' "$name") != "true 0" ]]; then
    docker logs --tail 30 "$name"; echo "The server stopped during startup; its log is above" >&2; exit 1
  fi
  sleep 5
done

echo "READY http://127.0.0.1:$port"
