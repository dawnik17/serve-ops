# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
"""What the text and multimodal payloads share: the request, the token budget and the files."""

import json
from pathlib import Path

from prompt import INSTRUCTION

ROOT = Path(__file__).resolve().parents[2]

# \n\n <start_of_image> <image_soft_token>×256 <end_of_image> \n\n
IMAGE_TOKENS = 256 + 3

# The fields each inference API adds to the chat request.
APIS = {
    "classify": {"use_activation": False},  # /classify
    "pooling": {  # /pooling
        "task": "classify",
        "use_activation": False,
        "encoding_format": "base64",
        "embed_dtype": "float32",
    },
    "completion": {
        "ignore_eos": True
    },  # /v1/chat/completions, exactly --output-tokens long
}


def request(images, text):
    content = [
        {"type": "text", "text": INSTRUCTION},
        *images,
        {"type": "text", "text": text},
    ]
    return {
        "messages": [{"role": "user", "content": content}],
        "add_generation_prompt": True,
    }


def budget(tokenizer, tokens, images=0, image_tokens=IMAGE_TOKENS):
    """The tokens left for the listing after the chat template, the instruction and the images."""
    messages = request([{"type": "image"}] * images, "X")["messages"]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    fixed = (
        len(tokenizer.encode(prompt, add_special_tokens=False)) - 1
    )  # all but the "X"
    return tokens - fixed - images * image_tokens


def cut(pieces, tokenizer, budget):
    """Concatenate pieces until the next one would exceed the token budget."""
    text = ""
    for piece in pieces:
        budget -= len(tokenizer.encode(piece, add_special_tokens=False))
        if budget < 0:
            return text
        text += piece


def save(requests, name, args):
    """One file per inference API: <out>/<name>-<api>.jsonl."""
    args.out.mkdir(parents=True, exist_ok=True)
    for api in args.inference:
        fields = APIS[api]
        if api == "completion":
            fields = {**fields, "max_tokens": args.output_tokens}
            api += f"-{args.output_tokens}out"
            
        out = args.out / f"{name}-{api}.jsonl"
        with out.open("w") as f:
            f.writelines(json.dumps({**r, **fields}) + "\n" for r in requests)
        print(
            f"{len(requests)} requests, {out.stat().st_size / 2**20:.0f} MiB -> {out}"
        )
