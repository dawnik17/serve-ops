"""
Faster Gemma 4 image encoding for vLLM 0.31 (from defect-detection-poc/kernels): 2.3x faster vision tower on H200.

Off by default; GEMMA4_FAST_VISION=1 turns it on. Same math as stock, but a different summation order, so the image
embeddings differ from stock vLLM's by rounding (as close to an fp32 reference as stock bf16) and a few answers can
change. The encoder compiles while the weights load, adding about two minutes to startup.

vLLM runs Hugging Face's vision tower on images padded to max_soft_tokens * 9 patches. The padding mask sends SDPA
to its memory-efficient kernel, and the mask builder and pooler sync with the host. Padding sits at the end of every
image, so the valid patches are a prefix: encoding only those needs no mask (SDPA picks FlashAttention), and a k x k
average pool over the patch grid reproduces the pooler without its one-hot matmul. The layers run under torch.compile.
"""

import torch
import torch.nn.functional as F
from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
from vllm.utils.torch_utils import (
    set_default_torch_dtype,
    set_torch_threads_for_runtime,
)

MAX_IMAGES_PER_CALL = 16


def encoder_layers(tower, x, position_ids):
    """Gemma4VisionEncoder.forward without its mask builder: without padding there is no mask and no host sync."""
    position_embeddings = tower.encoder.rotary_emb(x, position_ids)
    for layer in tower.encoder.layers:
        x = layer(
            x,
            attention_mask=None,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
        )
    return x


_compiled = None


def compiled_encoder_layers(tower, x, position_ids):
    global _compiled
    if _compiled is None:
        _compiled = torch.compile(encoder_layers, dynamic=True)
        # Dynamo specializes batch size 1, and 2 if it comes first (it equals position_ids' last dim). Compile 3, which
        # stays dynamic and covers 2 and up, and 1 now, instead of making later requests wait about a minute each.
        _compiled(tower, x[:1].repeat(3, 1, 1), position_ids[:1].repeat(3, 1, 1))
        _compiled(tower, x[:1], position_ids[:1])
    return _compiled(tower, x, position_ids)


def patch_grids(position_ids):
    """(valid patches, grid width, grid height) per image. This .tolist() is the only host sync of a batch."""
    per_image = [
        torch.stack([(p != -1).all(-1).sum(), p[:, 0].amax() + 1, p[:, 1].amax() + 1])
        for p in position_ids
    ]
    return [tuple(grid) for grid in torch.stack(per_image).tolist()]


def pool(tower, hidden, width, height):
    """Gemma4VisionPooler without its one-hot matmul: average each k x k block of the patch grid, then scale."""
    k = tower.config.pooling_kernel_size
    if width % k or height % k:
        raise ValueError(
            f"{width}x{height} patch grid is not a multiple of the {k}x{k} pooling kernel"
        )
    # Patches are row-major (x fastest), so the (height, width) grid matches Gemma4VisionPooler's order.
    grid = hidden.float().view(len(hidden), height, width, -1).permute(0, 3, 1, 2)
    pooled = (
        F.avg_pool2d(grid, k).flatten(2).transpose(1, 2) * tower.pooler.root_hidden_size
    )
    if tower.config.standardize:
        pooled = (pooled - tower.std_bias.float()) * tower.std_scale.float()
    return pooled


def encode_images(tower, pixel_values, position_ids, dtype):
    """Pooled soft tokens per image, from padded pixel values and patch positions (lists or stacked tensors)."""
    pixel_values, position_ids = list(pixel_values), list(position_ids)
    images_by_grid = {}
    for i, grid in enumerate(patch_grids(position_ids)):
        images_by_grid.setdefault(grid, []).append(i)
    tokens = [None] * len(pixel_values)
    for (n, width, height), images in images_by_grid.items():
        for start in range(0, len(images), MAX_IMAGES_PER_CALL):
            chunk = images[start : start + MAX_IMAGES_PER_CALL]
            pv = torch.stack([pixel_values[i][:n] for i in chunk])
            pos = torch.stack([position_ids[i][:n] for i in chunk])
            no_padding = torch.zeros(pos.shape[:2], dtype=torch.bool, device=pos.device)
            hidden = compiled_encoder_layers(
                tower, tower.patch_embedder(pv, pos, no_padding).to(dtype), pos
            )
            for i, image_tokens in zip(chunk, pool(tower, hidden, width, height)):
                tokens[i] = image_tokens.to(dtype)
    return tokens


class FastGemma4ForConditionalGeneration(Gemma4ForConditionalGeneration):
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        # vLLM's startup profiling sends video, not images, so compile the encoder here instead of on the first photo
        cfg, device = (
            self.vision_tower.config,
            next(self.vision_tower.parameters()).device,
        )
        side = 2 * cfg.pooling_kernel_size
        ys, xs = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
        pos = torch.stack([xs.flatten(), ys.flatten()], -1)[None].to(device)
        # torch.compile guards on the default dtype and thread count, which vLLM changes while loading: use serving's
        threads = torch.get_num_threads()
        set_torch_threads_for_runtime()
        self.vision_tower.eval()
        with torch.inference_mode(), set_default_torch_dtype(torch.float32):
            encode_images(
                self.vision_tower,
                torch.zeros(1, side * side, 3 * cfg.patch_size**2, device=device),
                pos,
                self.model_dtype,
            )
        torch.set_num_threads(threads)
        return loaded

    def _process_image_input(self, image_input):
        # LoRA on the vision tower needs vLLM's padded batch, which matches its adapter mapping.
        if self._enable_mm_lora:
            return super()._process_image_input(image_input)
        per_image = encode_images(
            self.vision_tower,
            image_input["pixel_values"],
            image_input["pixel_position_ids"],
            self.model_dtype,
        )
        projected = self.embed_vision(
            inputs_embeds=torch.cat(per_image).unsqueeze(0)
        ).squeeze(0)
        return list(projected.split([p.shape[0] for p in per_image]))
