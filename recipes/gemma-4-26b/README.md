# Gemma 4 26B A4B IT

Dynamo disaggregated serving vs vLLM on 8xH200 and workload as: 4 photos + 5k tokens in, 600 out. Dynamo disaggregation with four one-GPU prefill workers and two 2-GPU decode workers.  
A mixture-of-experts model (~4B active), BF16 weights.

## Throughput

Output tok/s by concurrency; percentages are against vLLM 8x TP=1.

**BF16**

| Concurrency   | 8           | 16          | 24              | 32               | 48               | 64               |
| ------------- | ----------- | ----------- | --------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | **1,176**   | **2,026**   | 2,507           | 3,212            | 4,080            | 5,342            |
| vLLM, 2x TP=4 | 1,155 (−2%) | 1,985 (−2%) | 2,494 (0%)      | 3,132 (−2%)      | 3,906 (−4%)      | 4,490 (−16%)     |
| Dynamo        | 1,083 (−8%) | 1,977 (−2%) | 2,675 **(+7%)** | 3,602 **(+12%)** | 5,127 **(+26%)** | 6,402 **(+20%)** |

**BF16 + MTP**

| Concurrency   | 8               | 16              | 24               | 32               | 48               | 64               |
| ------------- | --------------- | --------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 1,677           | 2,969           | 3,689            | 4,824            | 6,223            | 7,416            |
| vLLM, 2x TP=4 | **1,744** (+4%) | 2,819 (−5%)     | 3,685 (0%)       | 4,326 (−10%)     | 5,313 (−15%)     | 5,869 (−21%)     |
| Dynamo        | 1,627 (−3%)     | 2,986 **(+1%)** | 4,232 **(+15%)** | 5,514 **(+14%)** | 7,944 **(+28%)** | 9,747 **(+31%)** |

MTP: 3 draft tokens from `google/gemma-4-26B-A4B-it-assistant`. To turn it on, uncomment the last line
(`--speculative-config`) of each command in the YAMLs.

## Throughput within a latency target

BF16, highest output tok/s among the concurrencies above with time to first token p50 ≤ 1 s and time per token p90 ≤ 12 ms:

| vLLM                            | Dynamo                 | Gain     |
| ------------------------------- | ---------------------- | -------- |
| 5,328 (8x TP=1, concurrency 64) | 6,355 (concurrency 64) | **1.2x** |

Both meet the target at every concurrency above, so this is the concurrency-64 comparison.

## Latency under load

BF16, vLLM 8x TP=1 → Dynamo:

|                          | 32                       | 64                       |
| ------------------------ | ------------------------ | ------------------------ |
| Time to first token, p50 | **0.28** → 0.40 s (+40%) | **0.29** → 0.42 s (+48%) |
| Time per token, p90      | 9.5 → **8.2 ms** (−14%)  | 11.5 → **9.3 ms** (−19%) |
| Request time, p50        | 5.9 → **5.3 s** (−11%)   | 7.2 → **6.0 s** (−16%)   |

Dynamo's first token comes later (the request goes through a prefill worker, whose KV cache then moves to a decode
worker); every token after it comes faster. This table and the target table come from 20-minute runs.

## Run

```bash
kubectl config set-context --current --namespace=req-731

# Prepare Payload
M=/path/to/model
P=/path/to/payload
python3 utils/payload/multimodal/payload.py --model $M --images 4 --tokens 5000 --output-tokens 600 --image-tokens 257 --out runs/gemma4-26b/payloads

# vLLM
kubectl apply -f recipes/gemma-4-26b/dynamo/vllm.yaml && kubectl rollout status deployment/gemma-26b-vllm --timeout=30m

# One URL per replica, so requests go round-robin; the Service pins each connection to a random pod
U=$(kubectl get pods -l app=gemma-26b-vllm -o jsonpath='{range .items[*]}http://{.status.podIP}:8000,{end}')

MODEL=gemma4-26b-it perf/bench.sh gemma4-26b/vllm-8tp1 $U $P $M 8 16 24 32 48 64
kubectl delete -f recipes/gemma-4-26b/dynamo/vllm.yaml

# Dynamo
kubectl apply -f recipes/gemma-4-26b/dynamo/disagg.yaml && kubectl wait pods --all --for=condition=Ready --timeout=30m

# The model registers a few seconds after the pods
U=http://$(kubectl get svc gemma-26b-disagg-frontend -o jsonpath='{.spec.clusterIP}'):8000
until curl -s $U/v1/models | grep -q gemma4; do sleep 5; done  

# AIPerf Benchmark
MODEL=gemma4-26b-it perf/bench.sh gemma4-26b/4p-2tp2-skip $U $P $M 8 16 24 32 48 64
kubectl delete -f recipes/gemma-4-26b/dynamo/disagg.yaml
```
