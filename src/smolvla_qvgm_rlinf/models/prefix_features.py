"""Frozen SmolVLA prefix features for the lightweight Q-VGM critic."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class PrefixFeatureConfig:
    output_dim: int = 512
    projection_seed: int = 1000
    pooling: str = "layer_norm_masked_mean"


def make_fixed_projection(
    input_dim: int, output_dim: int, *, seed: int, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Create a reproducible Gaussian random projection on CPU."""
    if input_dim <= 0 or output_dim <= 0:
        raise ValueError("projection dimensions must be positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    projection = torch.randn(input_dim, output_dim, generator=generator, dtype=dtype)
    return projection / input_dim**0.5


def pool_prefix_hidden(
    hidden: torch.Tensor, pad_mask: torch.Tensor, projection: torch.Tensor
) -> torch.Tensor:
    """Layer-normalize tokens, masked-mean pool, then project to compact state."""
    if hidden.ndim != 3 or pad_mask.shape != hidden.shape[:2]:
        raise ValueError("hidden must be [B,L,D] and pad_mask must be [B,L]")
    if projection.shape[0] != hidden.shape[-1]:
        raise ValueError("projection input dimension does not match hidden size")
    mask = pad_mask.to(device=hidden.device, dtype=torch.bool)
    if torch.any(mask.sum(dim=1) == 0):
        raise ValueError("each prefix must contain at least one valid token")
    normalized = F.layer_norm(hidden.float(), (hidden.shape[-1],))
    weights = mask.unsqueeze(-1).to(normalized.dtype)
    pooled = (normalized * weights).sum(dim=1) / weights.sum(dim=1)
    return pooled @ projection.to(device=pooled.device, dtype=pooled.dtype)


class FrozenSmolVLAPrefixExtractor(nn.Module):
    """Extract compact features using the exact frozen SmolVLA prefix path."""

    def __init__(self, policy: nn.Module, config: PrefixFeatureConfig | None = None):
        super().__init__()
        self.policy = policy
        self.feature_config = config or PrefixFeatureConfig()
        hidden_size = int(policy.model.vlm_with_expert.config.text_config.hidden_size)
        self.register_buffer(
            "projection",
            make_fixed_projection(
                hidden_size,
                self.feature_config.output_dim,
                seed=self.feature_config.projection_seed,
            ),
            persistent=True,
        )
        self.policy.eval()
        for parameter in self.policy.parameters():
            parameter.requires_grad_(False)

    @property
    def config_dict(self) -> dict:
        return {**asdict(self.feature_config), "hidden_size": int(self.projection.shape[0])}

    @torch.inference_mode()
    def forward(self, batch: dict) -> torch.Tensor:
        normalized_batch = self.policy.normalize_inputs(dict(batch))
        images, image_masks = self.policy.prepare_images(normalized_batch)
        state = self.policy.prepare_state(normalized_batch)
        language_tokens, language_masks = self.policy.prepare_language(normalized_batch)
        model = self.policy.model
        prefix, pad_mask, attention_mask = model.embed_prefix(
            images, image_masks, language_tokens, language_masks, state=state
        )
        attention_2d = _make_attention_mask(pad_mask, attention_mask)
        position_ids = torch.cumsum(pad_mask, dim=1) - 1
        (prefix_hidden, _), _ = model.vlm_with_expert.forward(
            attention_mask=attention_2d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=False,
            fill_kv_cache=True,
        )
        return pool_prefix_hidden(prefix_hidden, pad_mask, self.projection)


def _make_attention_mask(pad_mask: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Local copy of SmolVLA prefix-LM mask construction to keep this module testable."""
    cumulative = torch.cumsum(attention_mask, dim=1)
    causal_blocks = cumulative[:, None, :] <= cumulative[:, :, None]
    valid = pad_mask[:, None, :] & pad_mask[:, :, None]
    return causal_blocks & valid
