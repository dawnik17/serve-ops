#!/bin/bash
# ./plugins/build.sh dynamo|vllm [--push]
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  dynamo) TAG=ghcr.io/dawnik17/serve-ops:dynamo-1.6.1; ARGS=(--build-arg BASE=nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.1 --build-arg RUN_AS=dynamo) ;;
  vllm)   TAG=ghcr.io/dawnik17/serve-ops:vllm-0.31.0;  ARGS=(--build-arg BASE=vllm/vllm-openai:v0.31.0 --build-arg RUN_AS=root) ;;
  *) echo "usage: $0 dynamo|vllm [--push]"; exit 1 ;;
esac
docker build "${ARGS[@]}" -t "$TAG" .
[[ "${2:-}" == --push ]] && docker push "$TAG"
echo "$TAG"
