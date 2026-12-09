# Gemma 4 26B A4B IT

Dynamo disaggregated serving vs vLLM on 8xH200 and workload as: 4 photos + 5k tokens in, 600 out. Dynamo disaggregation with four one-GPU prefill workers and two 2-GPU decode workers.  
A mixture-of-experts model (~4B active), BF16 weights.

## Throughput

Output tok/s by concurrency; Dynamo's % is against vLLM 8x TP=1, the faster vLLM setup at high load.

**BF16**

| Concurrency   | 8               | 16               | 24               | 32               | 48               | 64               |
| ------------- | --------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 1,020           | 1,636            | 2,179            | 2,902            | 3,847            | 4,858            |
| vLLM, 2x TP=4 | **1,136**       | 1,730            | 2,445            | 2,990            | 3,776            | 4,709            |
| Dynamo        | 1,055 **(+3%)** | 1,850 **(+13%)** | 2,480 **(+14%)** | 3,394 **(+17%)** | 4,687 **(+22%)** | 5,819 **(+20%)** |

**BF16 + MTP**

| Concurrency   | 8               | 16              | 24               | 32               | 48               | 64               |
| ------------- | --------------- | --------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 1,515           | 2,601           | 3,440            | 4,307            | 5,669            | 7,382            |
| vLLM, 2x TP=4 | 1,525           | 2,408           | 3,606            | 3,407            | 5,238            | 4,236            |
| Dynamo        | 1,609 **(+6%)** | 2,834 **(+9%)** | 3,782 **(+10%)** | 4,967 **(+15%)** | 7,002 **(+24%)** | 8,553 **(+16%)** |

MTP: 3 draft tokens from `google/gemma-4-26B-A4B-it-assistant`. To turn it on, uncomment the last line
(`--speculative-config`) of each command in the YAMLs.

## Throughput within a latency target

Highest measured output tok/s with time to first token p50 ≤ 1 s and time per token p90 ≤ 12 ms:

| vLLM                            | Dynamo                 | Gain     |
| ------------------------------- | ---------------------- | -------- |
| 2,902 (8x TP=1, concurrency 32) | 5,819 (concurrency 64) | **2.0x** |

## Latency under load

vLLM 8x TP=1 → Dynamo:

|                          | 32                       | 64                       |
| ------------------------ | ------------------------ | ------------------------ |
| Time to first token, p50 | 0.79 → **0.53 s** (−32%) | 1.07 → **0.55 s** (−48%) |
| Time per token, p90      | 10.0 → **8.1 ms** (−19%) | 12.3 → **9.4 ms** (−24%) |
| Request time, p50        | 6.6 → **5.4 s** (−18%)   | 6.9 → **6.1 s** (−11%)   |

## Run

```bash
kubectl config set-context --current --namespace=req-731

# Prepare Payload
M=/path/to/model
P=/path/to/payload
python3 utils/payload/multimodal/payload.py --model $M --images 4 --tokens 5000 --output-tokens 600 --image-tokens 257 --out runs/gemma4-26b/payloads

# vLLM
kubectl apply -f recipes/gemma-4-26b/dynamo/vllm.yaml && kubectl rollout status deployment/gemma-26b-vllm --timeout=30m
U=http://$(kubectl get svc gemma-26b-vllm -o jsonpath='{.spec.clusterIP}'):8000

MODEL=gemma4-26b-it perf/bench.sh gemma4-26b/vllm-8tp1 $U $P $M 8 16 24 32 48 64
kubectl delete -f recipes/gemma-4-26b/dynamo/vllm.yaml

# Dynamo
kubectl apply -f recipes/gemma-4-26b/dynamo/disagg-kernels.yaml && kubectl wait pods --all --for=condition=Ready --timeout=30m

# The model registers a few seconds after the pods
U=http://$(kubectl get svc gemma-26b-disagg-frontend -o jsonpath='{.spec.clusterIP}'):8000
until curl -s $U/v1/models | grep -q gemma4; do sleep 5; done  

# AIPerf Benchmark
MODEL=gemma4-26b-it perf/bench.sh gemma4-26b/4p-2tp2-skip $U $P $M 8 16 24 32 48 64
kubectl delete -f recipes/gemma-4-26b/dynamo/disagg-kernels.yaml
```
