#!/usr/bin/env bash
# AIPerf concurrency sweep with a payload from utils/payload. Run it on a cluster node: it reaches pod and Service
# IPs directly, while a kubectl port-forward tunnel would add latency.
# perf/bench.sh NAME URL PAYLOAD MODEL_DIR [CONCURRENCY...]   ->  runs/NAME/c<concurrency>/, e.g. NAME=gemma4-31b/4p-tp4
set -euo pipefail
name=$1 url=$2 payload=$3 tokenizer=$4; shift 4
model=${MODEL:-gemma4-31b-it} aiperf=${AIPERF:-/sadata/nikkothari/venvs/aiperf-toolbox/bin/aiperf}
out=$(dirname "$(realpath "$0")")/../runs/$name
tmp=$(mktemp --suffix .jsonl) && trap 'rm -f "$tmp"' EXIT

# AIPerf sends each line verbatim, so it must name the model and ask for a stream. At least 16 warm-up requests, so
# every worker has compiled its FA4 kernels (a worker's first prefill of a new shape takes 7-11 s).
jq -c --arg m "$model" '. + {model: $m, stream: true, stream_options: {include_usage: true}}' "$payload" > "$tmp"
for c in ${@:-1 4 16 48}; do
  "$aiperf" profile --model "$model" --tokenizer "$tokenizer" --url "$url" --endpoint-type chat --streaming \
    --input-file "$tmp" --custom-dataset-type raw-payload --concurrency "$c" --request-count $((8 * c)) \
    --warmup-request-count $((c < 16 ? 16 : c)) --ui none --no-gpu-telemetry --artifact-dir "$out/c$c"
done
