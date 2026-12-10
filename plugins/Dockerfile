# Built by build.sh: BASE is the Dynamo runtime or the official vLLM image, RUN_AS is that image's user.
ARG BASE=nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.1
FROM ${BASE}
ARG RUN_AS=dynamo
USER root
COPY pyproject.toml /tmp/plugins/
COPY gemma4 /tmp/plugins/gemma4
COPY gemma3 /tmp/plugins/gemma3
RUN pip install --no-cache-dir --no-deps --no-build-isolation /tmp/plugins && rm -rf /tmp/plugins
USER ${RUN_AS}
