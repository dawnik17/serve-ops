# Gemma 4 31B IT

Dynamo disaggregated serving vs vLLM on one 8x H200 node (`nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.1`, vLLM 0.31.0). Dynamo disaggregation with four one-GPU prefill workers and one 4-GPU decode worker.

Each request: 4 photos + 5k tokens in, 600 out.

## Throughput

Output tok/s by concurrency; percentages are against vLLM 8x TP=1.

**BF16**

| Concurrency   | 8              | 16               | 24               | 32               | 48               | 64               |
| ------------- | -------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 340            | 648              | 930              | 1,193            | 1,632            | 1,988            |
| vLLM, 2x TP=4 | 613 (+80%)     | 1,078 (+66%)     | 1,452 (+56%)     | 1,769 (+48%)     | 2,224 (+36%)     | 2,561 (+29%)     |
| Dynamo        | 615 **(+81%)** | 1,207 **(+86%)** | 1,782 **(+92%)** | 2,288 **(+92%)** | 3,031 **(+86%)** | 3,464 **(+74%)** |

**FP8**

| Concurrency   | 8              | 16               | 24               | 32               | 48               | 64               |
| ------------- | -------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1 | 459            | 871              | 1,248            | 1,575            | 2,158            | 2,617            |
| vLLM, 2x TP=4 | 662 (+44%)     | 1,182 (+36%)     | 1,594 (+28%)     | 1,939 (+23%)     | 2,410 (+12%)     | 2,795 (+7%)      |
| Dynamo        | 669 **(+46%)** | 1,320 **(+52%)** | 1,861 **(+49%)** | 2,409 **(+53%)** | 3,225 **(+49%)** | 4,143 **(+58%)** |

**BF16 + MTP**

| Concurrency         | 8                | 16               | 24               | 32               | 48               | 64               |
| ------------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1       | 742              | 1,342            | 1,837            | 2,261            | 2,895            | 3,333            |
| vLLM, 2x TP=4       | 1,139 (+53%)     | 1,833 (+37%)     | 2,306 (+25%)     | 2,647 (+17%)     | 3,033 (+5%)      | 3,259 (−2%)      |
| Dynamo, 4P + D TP=4 | 1,156 **(+56%)** | 2,248 **(+68%)** | 3,280 **(+79%)** | 3,401 **(+50%)** | 3,420 (+18%)     | 3,433 (+3%)      |
| Dynamo, 6P + D TP=2 | 939 (+26%)       | 1,781 (+33%)     | 2,399 (+31%)     | 3,038 (+34%)     | 3,780 **(+31%)** | 4,146 **(+24%)** |

**FP8 + MTP**

| Concurrency         | 8                | 16               | 24               | 32               | 48               | 64               |
| ------------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| vLLM, 8x TP=1       | 954              | 1,733            | 2,385            | 2,846            | 3,511            | 4,087            |
| vLLM, 2x TP=4       | **1,237** (+30%) | 1,975 (+14%)     | 2,526 (+6%)      | 2,875 (+1%)      | 3,315 (−6%)      | 3,577 (−12%)     |
| Dynamo, 4P + D TP=4 | 1,230 (+29%)     | 2,433 **(+40%)** | 3,416 **(+43%)** | 4,243 **(+49%)** | 4,362 **(+24%)** | 4,376 (+7%)      |
| Dynamo, 6P + D TP=2 | 1,040 (+9%)      | 2,089 (+21%)     | 2,678 (+12%)     | 3,495 (+23%)     | 4,034 (+15%)     | 4,770 **(+17%)** |

With MTP (3 draft tokens from `google/gemma-4-31B-it-assistant`), decode needs fewer GPUs and prefill becomes the  
bottleneck at high load, so (6P + D TP=2) takes over from (4P + D TP=4) at concurrency 48–64 with BF16 and at 64 with FP8.
To turn MTP on, uncomment the last line (`--speculative-config`) of each command in the YAMLs.

## Throughput within a response-time target

Highest output tok/s among the concurrencies above with median request time (from sending a request to receiving its
last token) within 10 s:

|      | vLLM                            | Dynamo                 | Gain     |
| ---- | ------------------------------- | ---------------------- | -------- |
| BF16 | 1,452 (2x TP=4, concurrency 24) | 3,031 (concurrency 48) | **2.1x** |
| FP8  | 1,939 (2x TP=4, concurrency 32) | 4,143 (concurrency 64) | **2.1x** |

## Request time under load

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/request-time-dark.svg">
  <img alt="Median request time by concurrency. With BF16, vLLM 2x TP=4 goes from 7.8 s to 14.9 s between 8 and 64 concurrent requests, Dynamo from 7.7 s to 10.1 s. With FP8, vLLM goes from 7.3 s to 13.7 s, Dynamo from 7.1 s to 9.2 s." src="figures/request-time.svg" width="100%">
</picture>

Both start level. By 64 concurrent requests vLLM's request time has nearly doubled, while Dynamo's has grown by about a
third. With MTP, Dynamo is level at 8 concurrent requests and finishes requests sooner from 16 up (4P + D TP=4 up to
32, 6P + D TP=2 above).

## Smooth streaming: far fewer mid-stream freezes

vLLM prefills each new prompt on the same GPUs that are streaming other answers, and those answers stop until it's
done. Dynamo prefills on separate GPUs. One typical request at 64 concurrent requests, BF16:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/streams-dark.svg">
  <img alt="One typical request at 64 concurrent requests, BF16. vLLM 2x TP=4 sends its first token at 0.6 s, freezes 23 times and finishes at 14.9 s. Dynamo sends its first token at 1.3 s, never freezes and finishes at 10.1 s." src="figures/streams.svg" width="100%">
</picture>

The vLLM answer above freezes 23 times and spends 7 of its 15 seconds frozen, including a 2.5 s stretch where only 7
tokens arrive. Dynamo's answer streams without a break and finishes 4.8 s sooner.

We measure the follow in the bekow table:

- **Freezes in a typical answer**: how many times the answer stopped streaming for more than 100 ms. Tokens normally
  arrive every 12–15 ms, so a freeze is a visible stall.
- **Time frozen in a typical answer**: those stalls added up.
- **Answers that froze at least once**: the share of all answers in the 20-minute run (about 5,000 for vLLM, 6,800 for
  Dynamo) with at least one stall.

| 64 concurrent requests, BF16     | vLLM 2x TP=4 | Dynamo      |
| -------------------------------- | ------------ | ----------- |
| Freezes in a typical answer      | 20           | **0**       |
| Time frozen in a typical answer  | 6.5 s        | **0 s**     |
| Answers that froze at least once | 100%         | **5%**      |



A typical answer is the median one. With FP8, the typical vLLM answer freezes 21 times and the typical Dynamo answer
not once.

## The trade-off: first token

vLLM's first token arrives sooner: by about half a second at 8–24 concurrent requests and by 0.1–0.3 s at 32–64; with
FP8 at 64, Dynamo's comes first. Dynamo prefills each prompt on one GPU, then moves its KV
cache to the decode worker. From there on, Dynamo pulls ahead, as the timeline above shows.

<details>
<summary>How these numbers were measured</summary>

- 419 different product listings, each with 4 photos: about 5k tokens in and exactly 600 out. Prefix caching is off on
  both sides.
- Both run vLLM 0.31.0 from the same Dynamo runtime image. Dynamo's decode workers don't process the photos a second
  time; outputs are identical.
- Every number comes from 20-minute runs: a fixed number of requests in flight, ramped up over 10 s and measured in
  steady state, while all of them are in flight. vLLM spreads requests over its data-parallel ranks itself.
- Freezes are measured at the client.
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
