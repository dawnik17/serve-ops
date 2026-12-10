# plugins

vLLM plugins, one package per model family. Each patch checks the model, so other models run stock.

- `gemma4/dynamo_decode.py`: Dynamo decode workers skip processing the photos again. Outputs are identical.
- `gemma4/vision.py`: 2.3x faster vision tower, same math as stock but different rounding: `GEMMA4_FAST_VISION=1`.
- `gemma3/model.py`: `Gemma3ForSequenceClassification`, Gemma 3 with a classification head.
- `gemma3/prefix_attention.py`: Gemma 3's image mask on FlashAttention instead of Triton, for generation and classification:
  `--attention-backend CUSTOM --disable-chunked-mm-input`.

```bash
./plugins/build.sh dynamo [--push]   # ghcr.io/dawnik17/serve-ops:dynamo-1.6.1
./plugins/build.sh vllm [--push]     # ghcr.io/dawnik17/serve-ops:vllm-0.31.0
```

Development: add `PYTHONPATH=/sadata/nikkothari/serve-ops/plugins` to use the PVC code; restart the pod after edits.
