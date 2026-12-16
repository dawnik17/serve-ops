# Gemma 4 31B IT

Dynamo disaggregated serving vs vLLM on one 8x H200 node (`nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.1`, vLLM 0.31.0). Dynamo disaggregation with four one-GPU prefill workers and one 4-GPU decode worker.

Each request: 4 photos + 5k tokens in, 600 out.

## Throughput

Output tok/s by concurrency; percentages are against vLLM 8x TP=1.

**BF16**

| Concurrency   | 8              | 16               | 24               | 32               | 48               | 64               |
| ------------- | -------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 341            | 646              | 930              | 1,183            | 1,630            | 1,977            |
| vLLM, 2x TP=4 | 610 (+79%)     | 1,072 (+66%)     | 1,447 (+56%)     | 1,751 (+48%)     | 2,195 (+35%)     | 2,525 (+28%)     |
| Dynamo        | 617 **(+81%)** | 1,199 **(+86%)** | 1,775 **(+91%)** | 2,293 **(+94%)** | 3,038 **(+86%)** | 3,515 **(+78%)** |

**FP8**

| Concurrency   | 8              | 16               | 24               | 32               | 48               | 64               |
| ------------- | -------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 462            | 871              | 1,240            | 1,573            | 2,169            | 2,620            |
| vLLM, 2x TP=4 | 673 (+46%)     | 1,179 (+35%)     | 1,592 (+28%)     | 1,926 (+22%)     | 2,381 (+10%)     | 2,731 (+4%)      |
| Dynamo        | 676 **(+46%)** | 1,315 **(+51%)** | 1,860 **(+50%)** | 2,412 **(+53%)** | 3,243 **(+50%)** | 4,135 **(+58%)** |

**BF16 + MTP**

| Concurrency         | 8                | 16               | 24               | 32               | 48               | 64               |
| ------------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1       | 751              | 1,347            | 1,828            | 2,244            | 2,908            | 3,328            |
| vLLM, 2x TP=4       | 1,135 (+51%)     | 1,818 (+35%)     | 2,292 (+25%)     | 2,638 (+18%)     | 3,046 (+5%)      | 3,295 (−1%)      |
| Dynamo, 4P + D TP=4 | 1,155 **(+54%)** | 2,202 **(+64%)** | 3,217 **(+76%)** | 3,460 **(+54%)** | 3,425 (+18%)     | 3,416 (+3%)      |
| Dynamo, 6P + D TP=2 | 940 (+25%)       | 1,761 (+31%)     | 2,368 (+30%)     | 3,023 (+35%)     | 3,762 **(+29%)** | 4,088 **(+23%)** |

**FP8 + MTP**

| Concurrency         | 8                | 16               | 24               | 32               | 48               | 64               |
| ------------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1       | 945              | 1,725            | 2,380            | 2,812            | 3,522            | 4,050            |
| vLLM, 2x TP=4       | 1,207 (+28%)     | 1,958 (+14%)     | 2,510 (+5%)      | 2,885 (+3%)      | 3,352 (−5%)      | 3,578 (−12%)     |
| Dynamo, 4P + D TP=4 | 1,228 **(+30%)** | 2,383 **(+38%)** | 3,360 **(+41%)** | 4,227 **(+50%)** | 4,377 **(+24%)** | 4,374 (+8%)      |
| Dynamo, 6P + D TP=2 | 1,033 (+9%)      | 2,055 (+19%)     | 2,624 (+10%)     | 3,442 (+22%)     | 3,987 (+13%)     | 4,719 **(+17%)** |

With MTP (3 draft tokens from `google/gemma-4-31B-it-assistant`), decode needs fewer GPUs and prefill becomes the  
bottleneck at high load, so (6P + D TP=2) takes over from (4P + D TP=4) at concurrency 48–64 with BF16 and at 64 with FP8.
To turn MTP on, uncomment the last line (`--speculative-config`) of each command in the YAMLs.

## Throughput within a latency target

Highest output tok/s among the concurrencies above with time to first token p50 ≤ 1.5 s and time per token p90 ≤ 20 ms:

|      | vLLM                            | Dynamo                 | Gain     |
| ---- | ------------------------------- | ---------------------- | -------- |
| BF16 | 1,759 (2x TP=4, concurrency 32) | 3,434 (concurrency 64) | **2.0x** |
| FP8  | 2,400 (2x TP=4, concurrency 48) | 4,115 (concurrency 64) | **1.7x** |

vLLM 2x TP=4 meets the FP8 target at concurrency 48 by 0.18 ms (time per token p90 19.82 ms); without it,
the FP8 gain would be 2.1x.

## Latency under load

vLLM 2x TP=4 → Dynamo:

|                          | 32                        | 48                        | 64                        |
| ------------------------ | ------------------------- | ------------------------- | ------------------------- |
| **BF16**                 |                           |                           |                           |
| Time to first token, p50 | **0.59** → 0.90 s (+52%)  | **0.79** → 0.92 s (+16%)  | **1.03** → 1.29 s (+25%)  |
| Time per token, p90      | 17.7 → **12.6 ms** (−29%) | 21.3 → **14.5 ms** (−32%) | 24.7 → **15.0 ms** (−39%) |
| Request time, p50        | 10.8 → **8.3 s** (−23%)   | 12.9 → **9.4 s** (−27%)   | 14.9 → **10.1 s** (−32%)  |
| **FP8**                  |                           |                           |                           |
| Time to first token, p50 | **0.46** → 0.77 s (+67%)  | **0.66** → 0.78 s (+20%)  | 0.95 → **0.81 s** (−15%)  |
| Time per token, p90      | 16.2 → **12.1 ms** (−25%) | 19.8 → **13.7 ms** (−31%) | 22.7 → **14.2 ms** (−37%) |
| Request time, p50        | 9.9 → **7.9 s** (−20%)    | 11.9 → **8.9 s** (−26%)   | 13.7 → **9.2 s** (−33%)   |

Dynamo's first token comes later, except with FP8 at concurrency 64: each prompt is prefilled on one GPU (vLLM 2x TP=4
spreads it over four), then its KV cache moves to the decode worker. Every token after it comes faster.

This table and the target table come from 20-minute runs: under sustained load, vLLM's first-token time keeps rising
for many minutes, so shorter runs understate it.

## Run (FP8)

```bash
kubectl config set-context --current --namespace=req-731

# Prepare Payload
M=/path/to/model
P=/path/to/payload
python3 utils/payload/multimodal/payload.py --model $M --images 4 --tokens 5000 --output-tokens 600 --image-tokens 257 --out runs/gemma4-31b/payloads

# vLLM
kubectl apply -f recipes/gemma-4-31b/dynamo/vllm.yaml && kubectl rollout status deployment/gemma-vllm --timeout=30m

# AIPerf Benchmarking
U=http://$(kubectl get pod -l app=gemma-vllm -o jsonpath='{.items[0].status.podIP}'):8000
perf/bench.sh gemma4-31b/vllm-dp8-fp8 $U $P $M 8 16 24 32 48 64
kubectl delete -f recipes/gemma-4-31b/dynamo/vllm.yaml

# Dynamo
kubectl apply -f recipes/gemma-4-31b/dynamo/disagg.yaml
kubectl wait pods --all --for=condition=Ready --timeout=30m

# the model registers a few seconds after the pods
U=http://$(kubectl get svc gemma-disagg-frontend -o jsonpath='{.spec.clusterIP}'):8000
until curl -s $U/v1/models | grep -q gemma4; do sleep 5; done  
perf/bench.sh gemma4-31b/4p-tp4-fp8-skip $U $P $M 8 16 24 32 48 64
kubectl delete -f recipes/gemma-4-31b/dynamo/disagg.yaml
```
