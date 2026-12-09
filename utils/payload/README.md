# Payloads

Freeze benchmark requests as JSONL files: write a product page from a product's details and its customer reviews,
cut to an exact number of input tokens, with or without product photos from `data/images`. The text only has to
look realistic, not make sense: these are for performance benchmarks.

```
prompt.py               # the task, and a product's details followed by endless reviews
common.py               # what both share: request body, token budget, file writing
text/payload.py         # the listing alone
multimodal/payload.py   # photos + the listing
```

## Usage

```bash
python3 utils/payload/text/payload.py --model <model>           # text-2000in-completion-16out.jsonl
python3 utils/payload/text/payload.py --model <model> --tokens 8000 --output-tokens 512
python3 utils/payload/multimodal/payload.py --model <model> --images 4 --tokens 4000 --side 896
python3 utils/payload/multimodal/payload.py --model <model> --inference classify pooling
```

Files land in `runs/perf/payloads/`, named after their settings, e.g. `multimodal-4img-896px-4000in-completion-16out.jsonl`.

| Flag | Default | |
|---|---|---|
| `--model` | required | the served model's folder or HF id; its tokenizer counts the tokens |
| `--requests` | 419 | requests per file |
| `--tokens` | 2000 | input tokens per request, images included |
| `--output-tokens` | 16 | tokens per completion |
| `--inference` | `completion` | any of `classify` (`/classify`), `pooling` (`/pooling`), `completion` (`/v1/chat/completions`); one file each |
| `--images` | 1 | photos per request (multimodal) |
| `--side` | 2048 | photo side the client sends; 2048 sends the originals (multimodal) |
| `--image-tokens` | 259 | tokens per photo beyond its placeholder (multimodal) |

## Notes

- Completion (generation) is the default. Its requests carry `ignore_eos: true` and `max_tokens: --output-tokens`, so
every reply is exactly that long, whether the model would have stopped earlier or not.
- Images are budgeted at 259 tokens each by default, Gemma 3's fixed cost. Other models count image tokens
differently, so pass `--image-tokens` for the model you benchmark: 257 for Gemma 4 with square photos.
- Input plus output tokens must fit the server's `--max-model-len`.
- For chat completions alone, AIPerf (`--synthetic-input-tokens-mean`, `--output-tokens-mean`, `--image-batch-size`) and `vllm bench serve --dataset-name random-mm` generate synthetic requests without these files.
