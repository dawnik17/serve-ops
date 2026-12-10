# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
"""
Freeze text-only benchmark requests: a product listing, --tokens input tokens long.
                                                                                         # Output Filename: text-<tokens>in-<inference>.jsonl
python3 utils/payload/text/payload.py --model <model>                                    # runs/perf/payloads/text-2000in-completion-16out.jsonl
python3 utils/payload/text/payload.py --model <model> --tokens 8000 --output-tokens 512  # text-8000in-completion-512out.jsonl
python3 utils/payload/text/payload.py --model <model> --inference classify pooling       # text-2000in-classify.jsonl and -pooling.jsonl
"""

import argparse
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)  # utils/payload: common.py and prompt.py
from common import APIS, ROOT, budget, cut, request, save
from prompt import PRODUCTS, listing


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
    ap.add_argument("--tokens", type=int, default=2000, help="input tokens per request")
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
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    left = budget(tokenizer, args.tokens)
    categories = list(PRODUCTS)
    requests = [
        request(
            [],
            cut(
                listing(random.Random(i), categories[i % len(categories)]),
                tokenizer,
                left,
            ),
        )
        for i in range(args.requests)
    ]

    save(requests, f"text-{args.tokens}in", args)


if __name__ == "__main__":
    main()
