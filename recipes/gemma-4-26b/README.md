# Gemma 4 26B A4B IT

Dynamo disaggregated serving vs vLLM on one 8x H200 node (`nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.1`, vLLM 0.31.0). Dynamo disaggregation with four one-GPU prefill workers and two 2-GPU decode workers.
A mixture-of-experts model (~4B active), BF16 weights.

Each request: 4 photos + 5k tokens in, 600 out.

## Throughput

Output tok/s by concurrency; percentages are against vLLM 8x TP=1, the best vLLM config under load.

**BF16**

| Concurrency   | 8           | 16          | 24              | 32               | 48               | 64               |
| ------------- | ----------- | ----------- | --------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | **1,165**   | **2,045**   | 2,519           | 3,225            | 4,101            | 5,355            |
| vLLM, 2x TP=4 | 1,151 (−1%) | 1,990 (−3%) | 2,493 (−1%)     | 3,134 (−3%)      | 3,923 (−4%)      | 4,626 (−14%)     |
| Dynamo        | 1,096 (−6%) | 2,021 (−1%) | 2,705 **(+7%)** | 3,633 **(+13%)** | 5,129 **(+25%)** | 6,391 **(+19%)** |

**BF16 + MTP**

| Concurrency   | 8               | 16              | 24               | 32               | 48               | 64               |
| ------------- | --------------- | --------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 1,673           | 3,020           | 3,717            | 4,865            | 6,275            | 7,431            |
| vLLM, 2x TP=4 | **1,752** (+5%) | 2,856 (−5%)     | 3,710 (0%)       | 4,359 (−10%)     | 5,312 (−15%)     | 5,916 (−20%)     |
| Dynamo        | 1,649 (−1%)     | 3,053 **(+1%)** | 4,297 **(+16%)** | 5,543 **(+14%)** | 7,958 **(+27%)** | 9,668 **(+30%)** |

MTP: 3 draft tokens from `google/gemma-4-26B-A4B-it-assistant`. To turn it on, uncomment the last line
(`--speculative-config`) of each command in the YAMLs.

## Throughput within a response-time target

Highest output tok/s among the concurrencies above with median request time (from sending a request to receiving its
last token) within 6.5 s:

|      | vLLM                            | Dynamo                 | Gain     |
| ---- | ------------------------------- | ---------------------- | -------- |
| BF16 | 3,225 (8x TP=1, concurrency 32) | 6,391 (concurrency 64) | **2.0x** |

## Request time under load

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/request-time-dark.svg">
  <img alt="Median request time by concurrency. With BF16, vLLM 8x TP=1 goes from 4.1 s to 7.2 s between 8 and 64 concurrent requests, Dynamo from 4.4 s to 6.0 s. With BF16 + MTP, vLLM goes from 2.9 s to 5.1 s, Dynamo from 2.9 s to 3.9 s." src="figures/request-time.svg" width="100%">
</picture>

vLLM is slightly quicker at light load. From 24 concurrent requests on, Dynamo's requests finish sooner, and by 64 its
request time has grown about half as much as vLLM's.

## Smooth streaming: far fewer mid-stream freezes

vLLM prefills each new prompt on the same GPUs that are streaming other answers, and those answers stop until it's
done. Dynamo prefills on separate GPUs. One typical request at 64 concurrent requests, BF16:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/streams-dark.svg">
  <img alt="One typical request at 64 concurrent requests, BF16. vLLM 8x TP=1 sends its first token at 0.3 s, freezes 7 times and finishes at 7.2 s. Dynamo sends its first token at 0.4 s, never freezes and finishes at 6.0 s." src="figures/streams.svg" width="100%">
</picture>

The vLLM answer above freezes 7 times, about once a second, and finishes 1.2 s after Dynamo's.

| 64 concurrent requests, BF16     | vLLM 8x TP=1 | Dynamo       |
| -------------------------------- | ------------ | ------------ |
| Freezes in a typical answer      | 7            | **0**        |
| Time frozen in a typical answer  | 1.0 s        | **0 s**      |
| Answers that froze at least once | 100%         | **0.5%**     |

What the rows mean:

- **Freezes in a typical answer**: how many times the answer stopped streaming for more than 100 ms. Tokens normally
  arrive about every 9 ms, so a freeze is a visible stall.
- **Time frozen in a typical answer**: those stalls added up.
- **Answers that froze at least once**: the share of all answers in the 20-minute run (about 10,500 for vLLM, 12,500
  for Dynamo) with at least one stall.

A typical answer is the median one.

## The trade-off: first token

vLLM's first token arrives about 0.1 s sooner: Dynamo prefills each prompt on one GPU, then moves its KV cache to a
decode worker. From there on, Dynamo pulls ahead, as the timeline above shows.

<details>
<summary>How these numbers were measured</summary>

- 419 different product listings, each with 4 photos: about 5k tokens in and exactly 600 out. Prefix caching is off on
  both sides.
- Both run vLLM 0.31.0 from the same Dynamo runtime image. Dynamo's decode workers don't process the photos a second
  time; outputs are identical.
- Every number comes from 20-minute runs: a fixed number of requests in flight, ramped up over 10 s and measured in
  steady state, while all of them are in flight. vLLM runs as separate pods and gets requests round-robin.
- Freezes are measured at the client.
- `perf/readme_figures.py` rebuilds the figures and numbers from the runs.

</details>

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

# Each concurrency runs for DURATION seconds (default 1200)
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
