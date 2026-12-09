"""vLLM plugin, found through custom_kernels-0.1.0.dist-info when this folder is on PYTHONPATH."""


def register():
    try:
        from . import dynamo_decode  # noqa: F401  (patches on import)
    except ImportError:  # plain vLLM, no Dynamo
        pass
