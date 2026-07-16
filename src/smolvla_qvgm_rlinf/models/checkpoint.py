"""Compatibility loader for the pinned SmolVLA base checkpoint."""

import json
from pathlib import Path

from draccus import decode
import safetensors.torch
import torch

from lerobot.common.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.configs.types import FeatureType, PolicyFeature


NON_MODEL_CONFIG_FIELDS = {
    "push_to_hub",
    "repo_id",
    "private",
    "tags",
    "license",
}


def _identity_stats(state_dim: int, action_dim: int) -> dict:
    return {
        "observation.state": {
            "mean": torch.zeros(state_dim),
            "std": torch.ones(state_dim),
        },
        "action": {
            "mean": torch.zeros(action_dim),
            "std": torch.ones(action_dim),
        },
    }


def load_smolvla_checkpoint(
    checkpoint: str | Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    state_dim: int = 8,
    action_dim: int = 7,
    num_steps: int | None = None,
    dataset_stats: dict | None = None,
) -> SmolVLAPolicy:
    checkpoint = Path(checkpoint).expanduser().resolve()
    config_path = checkpoint / "config.json"
    weights_path = checkpoint / "model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"SmolVLA checkpoint must contain config.json and model.safetensors: {checkpoint}"
        )

    raw = json.loads(config_path.read_text())
    if raw.pop("type", None) != "smolvla":
        raise ValueError(f"Not a SmolVLA checkpoint: {config_path}")
    for key in NON_MODEL_CONFIG_FIELDS:
        raw.pop(key, None)
    config = decode(SmolVLAConfig, raw)
    config.device = device
    # All learned VLM weights are present in the policy checkpoint. Avoid a
    # redundant backbone download before loading them.
    config.load_vlm_weights = False
    if num_steps is not None:
        config.num_steps = int(num_steps)
    config.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
        "observation.images.agentview": PolicyFeature(
            type=FeatureType.VISUAL, shape=(3, 256, 256)
        ),
        "observation.images.wrist": PolicyFeature(
            type=FeatureType.VISUAL, shape=(3, 256, 256)
        ),
    }
    config.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))
    }

    stats = dataset_stats or _identity_stats(state_dim, action_dim)
    policy = SmolVLAPolicy(config, dataset_stats=stats)
    missing, unexpected = safetensors.torch.load_model(
        policy, weights_path, strict=False, device=device
    )
    allowed_missing = {
        "normalize_inputs.buffer_observation_state.mean",
        "normalize_inputs.buffer_observation_state.std",
        "normalize_targets.buffer_action.mean",
        "normalize_targets.buffer_action.std",
        "unnormalize_outputs.buffer_action.mean",
        "unnormalize_outputs.buffer_action.std",
    }
    if set(missing) - allowed_missing:
        raise RuntimeError(f"Unexpected missing SmolVLA weights: {sorted(missing)}")
    if unexpected:
        raise RuntimeError(f"Unexpected SmolVLA weights: {sorted(unexpected)}")
    policy.to(device=device, dtype=dtype)
    policy.eval()
    return policy
