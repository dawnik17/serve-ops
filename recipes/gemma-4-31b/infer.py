"""Send one image + text request to the vLLM server and print the reply."""

import base64
import json
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8000"
IMAGE = (
    Path(__file__).resolve().parents[2] / "data/images/cigarette_box-good-005_001.jpg"
)
TEXT = "What do you see in the image? Please describe it in 250 words."

model = json.load(urllib.request.urlopen(f"{URL}/v1/models"))["data"][0]["id"]
image = "data:image/jpeg;base64," + base64.b64encode(IMAGE.read_bytes()).decode()
body = {
    "model": model,
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image}},
                {"type": "text", "text": TEXT},
            ],
        }
    ],
    "max_tokens": 256,
    "ignore_eos": False,
    "temperature": 0.0,
}

request = urllib.request.Request(
    f"{URL}/v1/chat/completions",
    json.dumps(body).encode(),
    {"Content-Type": "application/json"},
)
out = json.load(urllib.request.urlopen(request))
choice, usage = out["choices"][0], out["usage"]
print(choice["message"]["content"])
print(
    f"prompt_tokens={usage['prompt_tokens']} completion_tokens={usage['completion_tokens']} "
    f"finish={choice['finish_reason']}"
)
