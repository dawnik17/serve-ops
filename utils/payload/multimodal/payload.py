# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
"""
Freeze image + text benchmark requests: --images product photos and a listing, --tokens input tokens in all.

python3 utils/payload/multimodal/payload.py --model <model>                           # runs/perf/payloads/multimodal-1img-2000in-completion-16out.jsonl
python3 utils/payload/multimodal/payload.py --model <model> --images 4 --tokens 4000  # multimodal-4img-4000in-completion-16out.jsonl
python3 utils/payload/multimodal/payload.py --model <model> --side 896                # multimodal-1img-896px-...: photos resized by the client
"""

import argparse
import base64
import functools
import io
import random
import sys
from pathlib import Path

from PIL import Image
from transformers import AutoTokenizer

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)  # utils/payload: common.py and prompt.py
from common import APIS, IMAGE_TOKENS, ROOT, budget, cut, request, save
from prompt import listing


@functools.cache
def image_uri(path, side):
    if side >= 2048:  # the originals, byte for byte
        data = path.read_bytes()
    else:
        buffer = io.BytesIO()
        Image.open(path).convert("RGB").resize(
            (side, side), Image.Resampling.BILINEAR
        ).save(buffer, "JPEG", quality=95)
        data = buffer.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model",
        required=True,
        help="the served model's folder or HF id, for its tokenizer",
    )
    ap.add_argument("--requests", type=int, default=419)
    ap.add_argument(
        "--tokens",
        type=int,
        default=2000,
        help="input tokens per request, images included",
    )
    ap.add_argument(
        "--output-tokens", type=int, default=16, help="tokens per completion"
    )
    ap.add_argument(
        "--inference",
        choices=APIS,
        nargs="+",
        default=["completion"],
        help="one file per API",
    )
    ap.add_argument(
        "--out", type=Path, default=ROOT / "runs/perf/payloads", help="folder"
    )
    ap.add_argument("--images", type=int, default=1, help="photos per request")
    ap.add_argument(
        "--side",
        type=int,
        default=2048,
        help="photo side the client sends (2048: the originals)",
    )
    ap.add_argument("--photos", type=Path, default=ROOT / "data/images", help="folder")
    ap.add_argument(
        "--image-tokens",
        type=int,
        default=IMAGE_TOKENS,
        help="tokens per photo beyond its placeholder",
    )
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    left = budget(tokenizer, args.tokens, args.images, args.image_tokens)
    paths = sorted(args.photos.glob("*.jpg"))
    random.Random(0).shuffle(paths)
    requests = []
    for i in range(args.requests):
        photos = [paths[(i + j) % len(paths)] for j in range(args.images)]
        images = [
            {"type": "image_url", "image_url": {"url": image_uri(p, args.side)}}
            for p in photos
        ]
        text = cut(
            listing(random.Random(i), photos[0].name.split("-")[0]), tokenizer, left
        )
        requests.append(request(images, text))

    side = "" if args.side >= 2048 else f"-{args.side}px"
    save(requests, f"multimodal-{args.images}img{side}-{args.tokens}in", args)


if __name__ == "__main__":
    main()
