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

## Throughput within a response-time target

Highest output tok/s among the concurrencies above with median request time (from sending a request to receiving its
last token) within 10 s:

|      | vLLM                            | Dynamo                 | Gain     |
| ---- | ------------------------------- | ---------------------- | -------- |
| BF16 | 1,447 (2x TP=4, concurrency 24) | 3,038 (concurrency 48) | **2.1x** |
| FP8  | 1,926 (2x TP=4, concurrency 32) | 4,135 (concurrency 64) | **2.1x** |

## Request time under load

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/request-time-dark.svg">
  <img alt="Median request time by concurrency. With BF16, vLLM 2x TP=4 goes from 7.8 s to 15.1 s between 8 and 64 concurrent requests, Dynamo from 7.7 s to 10.7 s. With FP8, vLLM goes from 7.1 s to 14.0 s, Dynamo from 7.1 s to 9.2 s." src="figures/request-time.svg" width="100%">
</picture>

Both start level. By 64 concurrent requests vLLM's request time has nearly doubled, while Dynamo's has grown by about a
third. With MTP, Dynamo also finishes requests sooner at every load (4P + D TP=4 up to 32 concurrent requests,
6P + D TP=2 above).

## Smooth streaming: no mid-stream freezes

vLLM prefills each new prompt on the same GPUs that are streaming other answers, and those answers stop until it's
done. Dynamo prefills on separate GPUs. One typical request at 32 concurrent requests, BF16:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/streams-dark.svg">
  <img alt="One typical request at 32 concurrent requests, BF16. vLLM 2x TP=4 sends its first token at 0.5 s, freezes 12 times and finishes at 10.8 s. Dynamo sends its first token at 0.9 s, never freezes and finishes at 8.3 s." src="figures/streams.svg" width="100%">
</picture>

| 32 concurrent requests, BF16 | vLLM 2x TP=4 | Dynamo    |
| ---------------------------- | ------------ | --------- |
| Requests that froze          | all          | **none**  |
| Freezes per request          | 10           | **0**     |
| Longest gap between tokens   | 404 ms       | **25 ms** |

A freeze is a gap of more than 100 ms between two tokens; the longest gap is for a typical request. At 64 concurrent
requests, vLLM freezes about 20 times in every request, Dynamo in about 1 request in 20 (1 in 4 with FP8), once.

## The trade-off: first token

vLLM's first token arrives about half a second sooner (more at 64 concurrent requests with BF16, where Dynamo's prefill
GPUs saturate): Dynamo prefills each prompt on one GPU, then moves its KV cache to the decode worker. From there on,
Dynamo pulls ahead, as the timeline above shows.

<details>
<summary>How these numbers were measured</summary>

- 419 different product listings, each with 4 photos: about 5k tokens in and exactly 600 out. Prefix caching is off on
  both sides.
- Both run vLLM 0.31.0 from the same Dynamo runtime image. Dynamo's decode workers don't process the photos a second
  time; outputs are identical.
- A fixed number of requests in flight, ramped up over 10 s and measured only while all of them are in flight. vLLM
  spreads requests over its data-parallel ranks itself. 20-minute runs reproduce the request times within 2.5% (one
  cell: 5%).
- Freezes are measured at the client, in 20-minute runs.
- `perf/readme_figures.py` rebuilds the figures and numbers from the runs.

</details>

## Run (FP8)

```bash
kubectl config set-context --current --namespace=req-731

# Prepare Payload
M=/path/to/model
P=/path/to/payload
python3 utils/payload/multimodal/payload.py --model $M --images 4 --tokens 5000 --output-tokens 600 --image-tokens 257 --out runs/gemma4-31b/payloads

# vLLM
kubectl apply -f recipes/gemma-4-31b/dynamo/vllm.yaml && kubectl rollout status deployment/gemma-vllm --timeout=30m

# AIPerf Benchmarking: each concurrency runs for DURATION seconds (default 1200)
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
