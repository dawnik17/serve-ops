#!/usr/bin/env bash
# perf/bench.sh NAME URL PAYLOAD MODEL_DIR [CONCURRENCY...]   ->  runs/NAME/c<concurrency>/, e.g. NAME=gemma4-31b/4p-tp4
# URL may be a comma-separated list (one per independent replica); AIPerf sends requests to them round-robin.
set -euo pipefail
name=$1 url=$2 payload=$3 tokenizer=$4; shift 4
urls=(); for u in ${url//,/ }; do urls+=(--url "$u"); done
model=${MODEL:-gemma4-31b-it} aiperf=${AIPERF:-/sadata/nikkothari/venvs/aiperf-toolbox/bin/aiperf}
out=$(dirname "$(realpath "$0")")/../runs/$name
tmp=$(mktemp --suffix .jsonl) && trap 'rm -f "$tmp"' EXIT

# AIPerf sends each line verbatim, so it must name the model and ask for a stream. At least 16 warm-up requests, so
# every worker has compiled its FA4 kernels (a worker's first prefill of a new shape takes 7-11 s).
# Each concurrency runs for DURATION seconds (default 20 min) after a 10 s ramp-up. The ramp and the final drain are
# about 1% of that, so AIPerf's totals match the steady state.
jq -c --arg m "$model" '. + {model: $m, stream: true, stream_options: {include_usage: true}}' "$payload" > "$tmp"
for c in ${@:-1 4 16 48}; do
  "$aiperf" profile --model "$model" --tokenizer "$tokenizer" "${urls[@]}" --endpoint-type chat --streaming \
    --input-file "$tmp" --custom-dataset-type raw-payload --concurrency "$c" --concurrency-ramp-duration 10 \
    --benchmark-duration "${DURATION:-1200}" --benchmark-grace-period inf --warmup-request-count $((c < 16 ? 16 : c)) \
    --ui none --no-gpu-telemetry --artifact-dir "$out/c$c"
done
