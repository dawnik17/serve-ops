"""Gemma 4 optimisations. vLLM calls register() in every process, whatever the model, so each patch checks for Gemma 4."""

import os


def register():
    try:
        from . import dynamo_decode  # noqa: F401  (patches on import)
    except ImportError:  # plain vLLM, no Dynamo
        pass
    if os.environ.get("GEMMA4_FAST_VISION") == "1":
        from vllm import ModelRegistry

        ModelRegistry.register_model(
            "Gemma4ForConditionalGeneration",
            "gemma4.vision:FastGemma4ForConditionalGeneration",
        )
