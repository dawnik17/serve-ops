# Gemma 4 31B IT

Dynamo disaggregated serving vs vLLM on one 8x H200 node (`nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.1`, vLLM 0.31.0). Dynamo disaggregation with four one-GPU prefill workers and one 4-GPU decode worker.

Each request: 4 photos + 5k tokens in, 600 out.

## Throughput

Output tok/s by concurrency; Dynamo's % is against the faster vLLM row.

**BF16**

| Concurrency   | 8             | 16              | 24               | 32               | 48               | 64               |
| ------------- | ------------- | --------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 323           | 626             | 888              | 1,149            | 1,596            | 1,926            |
| vLLM, 2x TP=4 | 557           | 1,063           | 1,386            | 1,737            | 2,155            | 2,519            |
| Dynamo        | 578 **(+4%)** | 1,120 **(+5%)** | 1,637 **(+18%)** | 2,067 **(+19%)** | 2,731 **(+27%)** | 3,179 **(+26%)** |

**FP8**

| Concurrency   | 8             | 16              | 24               | 32               | 48               | 64               |
| ------------- | ------------- | --------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 444           | 839             | 1,161            | 1,476            | 2,102            | 2,505            |
| vLLM, 2x TP=4 | **663**       | 1,186           | 1,535            | 1,969            | 2,359            | 2,677            |
| Dynamo        | 656 **(−1%)** | 1,236 **(+4%)** | 1,719 **(+12%)** | 2,220 **(+13%)** | 2,937 **(+25%)** | 3,716 **(+39%)** |

**BF16 + MTP**

| Concurrency         | 8               | 16               | 24               | 32               | 48               | 64               |
| ------------------- | --------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1       | 651             | 1,191            | 1,723            | 2,085            | 2,784            | 3,186            |
| vLLM, 2x TP=4       | **1,104**       | 1,744            | 2,133            | 2,563            | 3,007            | 3,285            |
| Dynamo, 4P + D TP=4 | 1,093 **(−1%)** | 2,005 **(+15%)** | 2,803 **(+31%)** | 2,966 **(+16%)** | 3,203 (+7%)      | 3,243 (−1%)      |
| Dynamo, 6P + D TP=2 | 905 (−18%)      | 1,641 (−6%)      | 2,216 (+4%)      | 2,800 (+9%)      | 3,496 **(+16%)** | 3,862 **(+18%)** |

**FP8 + MTP**

| Concurrency         | 8               | 16               | 24               | 32               | 48               | 64               |
| ------------------- | --------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1       | 925             | 1,419            | 2,163            | 2,610            | 3,388            | 3,922            |
| vLLM, 2x TP=4       | 1,171           | 1,884            | 2,317            | 2,788            | 3,300            | 3,590            |
| Dynamo, 4P + D TP=4 | 1,176 **(+0%)** | 2,115 **(+12%)** | 2,992 **(+29%)** | 3,760 **(+35%)** | 4,105 **(+21%)** | 4,107 (+5%)      |
| Dynamo, 6P + D TP=2 | 1,006 (−14%)    | 1,867 (−1%)      | 2,525 (+9%)      | 3,214 (+15%)     | 3,739 (+10%)     | 4,410 **(+12%)** |

With MTP (3 draft tokens from `google/gemma-4-31B-it-assistant`), decode needs fewer GPUs and prefill becomes the
bottleneck at high load, so `disagg-6p.yaml` (6P + D TP=2) takes over from `disagg-kernels.yaml` (4P + D TP=4) at
concurrency 48–64. To turn MTP on, uncomment the last line (`--speculative-config`) of each command in the YAMLs.

## Throughput within a latency target

Highest measured output tok/s with time to first token p50 ≤ 1.5 s and time per token p90 ≤ 20 ms:

|      | vLLM                            | Dynamo                 | Gain     |
| ---- | ------------------------------- | ---------------------- | -------- |
| BF16 | 1,063 (2x TP=4, concurrency 16) | 2,731 (concurrency 48) | **2.6x** |
| FP8  | 1,476 (8x TP=1, concurrency 32) | 3,716 (concurrency 64) | **2.5x** |

## Latency under load

vLLM 2x TP=4 → Dynamo:

|                          | 32                        | 48                        | 64                        |
| ------------------------ | ------------------------- | ------------------------- | ------------------------- |
| **BF16**                 |                           |                           |                           |
| Time to first token, p50 | 2.53 → **1.06 s** (−58%)  | 3.61 → **1.02 s** (−72%)  | 3.96 → **2.13 s** (−46%)  |
| Time per token, p90      | 16.8 → **12.6 ms** (−25%) | 20.1 → **14.4 ms** (−28%) | 22.6 → **14.9 ms** (−34%) |
| Request time, p50        | 11.0 → **8.5 s** (−23%)   | 13.3 → **9.5 s** (−28%)   | 14.5 → **10.9 s** (−25%)  |
| **FP8**                  |                           |                           |                           |
| Time to first token, p50 | 2.01 → **0.93 s** (−54%)  | 2.99 → **0.92 s** (−69%)  | 3.33 → **0.93 s** (−72%)  |
| Time per token, p90      | 14.6 → **12.1 ms** (−17%) | 18.4 → **13.6 ms** (−26%) | 21.2 → **14.1 ms** (−33%) |
| Request time, p50        | 9.5 → **8.0 s** (−15%)    | 12.2 → **9.0 s** (−26%)   | 14.0 → **9.3 s** (−34%)   |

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
kubectl apply -f recipes/gemma-4-31b/dynamo/disagg-kernels.yaml
kubectl wait pods --all --for=condition=Ready --timeout=30m

# the model registers a few seconds after the pods
U=http://$(kubectl get svc gemma-disagg-frontend -o jsonpath='{.spec.clusterIP}'):8000
until curl -s $U/v1/models | grep -q gemma4; do sleep 5; done  
perf/bench.sh gemma4-31b/4p-tp4-fp8-skip $U $P $M 8 16 24 32 48 64
kubectl delete -f recipes/gemma-4-31b/dynamo/disagg-kernels.yaml
```
