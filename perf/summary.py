"""
Compare perf/bench.sh runs side by side, one row per concurrency.

python3 perf/summary.py gemma4-31b/vllm-dp8 gemma4-31b/4p-tp4

steady: TTFT once the first `concurrency` requests, which all arrive at once, are excluded.
kv: Dynamo's estimate of the KV handoff, from prefill done to the first token (disaggregated runs).
"""

import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"


def pct(values, p):
    return sorted(values)[int(p * (len(values) - 1))]


print(
    f"{'run':16}{'conc':>5}{'tok/s':>7}{'req/s':>6}{'TTFT50':>8}{'steady50':>9}{'steady90':>9}"
    f"{'ITL50':>7}{'ITL90':>7}{'kv ms':>7}{'ok':>11}"
)
for run in sys.argv[1:]:
    for d in sorted((RUNS / run).glob("c*"), key=lambda d: int(d.name[1:])):
        a = json.load(open(d / "profile_export_aiperf.json"))
        reqs = [json.loads(line) for line in open(d / "profile_export.jsonl")]
        reqs = sorted(
            (r for r in reqs if r["metadata"]["benchmark_phase"] == "profiling"),
            key=lambda r: r["metadata"]["request_start_ns"],
        )
        steady = [
            r["metrics"]["time_to_first_token"]["value"] / 1000
            for r in reqs[int(d.name[1:]) :]
        ]
        metrics = json.load(open(d / "server_metrics_export.json"))["metrics"]
        kv = metrics.get(
            "dynamo_component_router_kv_transfer_estimated_latency_seconds", {}
        ).get("series")
        print(
            f"{Path(run).name:16}{d.name[1:]:>5}{a['output_token_throughput']['avg']:7.0f}{a['request_throughput']['avg']:6.2f}"
            f"{a['time_to_first_token']['p50'] / 1000:8.2f}{pct(steady, .5):9.2f}{pct(steady, .9):9.2f}"
            f"{a['inter_token_latency']['p50']:7.1f}{a['inter_token_latency']['p90']:7.1f}"
            f"{kv[0]['stats'].get('avg', 0) * 1000 if kv else 0:7.0f}"
            f"{a['completed_request_count']['avg']:6.0f}/{a['request_count']['avg']:.0f}"
        )
