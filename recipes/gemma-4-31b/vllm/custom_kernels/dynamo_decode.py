"""
Dynamo decode workers skip loading and processing the photos again.

Prefill already sends the KV cache and the prompt with each image expanded to its soft tokens
(expanded_prompt_token_ids), and Dynamo uses those ids when decode loaded no media. Decode only computes the
prompt's last token, which is text, so it never needs the pixels.
"""
from dynamo.common.constants import DisaggregationMode
from dynamo.vllm.multimodal_utils import request_processor as rp

_prepare_input = rp.VllmMultimodalRequestProcessor.prepare_input


async def prepare_input(self, request, request_id, context, mode):
    handoff = ((request.get("prefill_result") or {}).get("disaggregated_params") or {}).get("embedding_params") or {}
    media = request.get("multi_modal_data")
    if mode == DisaggregationMode.DECODE and media and handoff.get("expanded_prompt_token_ids"):
        request = {**request, "multi_modal_data": {k: v for k, v in media.items() if k != rp.IMAGE_URL_KEY} or None}
    return await _prepare_input(self, request, request_id, context, mode)


rp.VllmMultimodalRequestProcessor.prepare_input = prepare_input
