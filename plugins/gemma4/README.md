# gemma4

vLLM plugin for Gemma 4, for both plain vLLM and Dynamo's vLLM workers.

- `dynamo_decode.py`: Dynamo decode workers skip processing the photos again. Outputs are identical.

Production: build the image and use it in the manifests.

```bash
docker build -t ghcr.io/dawnik17/vllm-runtime:1.6.1-gemma4 plugins/gemma4
docker push ghcr.io/dawnik17/vllm-runtime:1.6.1-gemma4
```

Development: same image, plus `PYTHONPATH=/sadata/nikkothari/serve-ops/plugins/gemma4` in the workers.
Python then imports the code from the PVC, so an edit only needs a pod restart. Rebuild when `pyproject.toml` changes.
