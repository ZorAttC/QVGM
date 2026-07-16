"""Convert RLinf CollectEpisode pickle files into replay trajectories."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rlinf.data.embodied_io_struct import Trajectory


def load_collected_episode(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate one CollectEpisode pickle artifact."""
    with Path(path).open("rb") as handle:
        episode = pickle.load(handle)
    action_count = len(episode["actions"])
    if len(episode["observations"]) != action_count + 1:
        raise ValueError("collected episode must contain one more observation than actions")
    for key in ("rewards", "terminated", "truncated", "infos"):
        if len(episode[key]) != action_count + 1:
            raise ValueError(f"{key} must contain a reset entry plus one entry per action")
    return episode


def _stack(values: list[Any], *, dtype: torch.dtype | None = None) -> torch.Tensor:
    tensors = [torch.as_tensor(np.asarray(value)) for value in values]
    result = torch.stack(tensors)
    return result.to(dtype=dtype) if dtype is not None else result


def _observation_tensors(observations: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    mapping = {
        "main_images": "main_images",
        "wrist_images": "wrist_images",
        "states": "states",
    }
    output = {}
    for source, target in mapping.items():
        if all(source in observation for observation in observations):
            output[target] = _stack([observation[source] for observation in observations])
    return output


def episode_to_trajectory(
    episode: dict[str, Any], *, model_weights_id: str
) -> Trajectory:
    """Convert one state-aligned pickle episode to an RLinf ``Trajectory``."""
    action_count = len(episode["actions"])
    observations = episode["observations"]
    actions = _stack(episode["actions"], dtype=torch.float32).unsqueeze(1)
    rewards = _stack(episode["rewards"][1:], dtype=torch.float32).reshape(action_count, 1, 1)
    terminations = _stack(episode["terminated"][1:], dtype=torch.bool).reshape(action_count, 1, 1)
    truncations = _stack(episode["truncated"][1:], dtype=torch.bool).reshape(action_count, 1, 1)

    curr_obs = {
        key: value.unsqueeze(1)
        for key, value in _observation_tensors(observations[:-1]).items()
    }
    next_obs = {
        key: value.unsqueeze(1)
        for key, value in _observation_tensors(observations[1:]).items()
    }

    step_infos = episode["infos"][1:]
    forward_inputs: dict[str, torch.Tensor] = {}
    tensor_info_fields = {
        "predicted_action_chunk": torch.float32,
        "executed_chunk_prefix": torch.float32,
        "model_action_before_clip": torch.float32,
        "initial_noise_seed": torch.long,
        "task_id": torch.long,
        "task_reset_state_id": torch.long,
    }
    for key, dtype in tensor_info_fields.items():
        if all(key in info for info in step_infos):
            value = _stack([info[key] for info in step_infos], dtype=dtype)
            forward_inputs[key] = value.unsqueeze(1)

    return Trajectory(
        max_episode_length=action_count,
        model_weights_id=model_weights_id,
        actions=actions,
        rewards=rewards,
        terminations=terminations,
        truncations=truncations,
        dones=torch.logical_or(terminations, truncations),
        prev_logprobs=torch.zeros(action_count, 1, actions.shape[-1]),
        prev_values=torch.zeros(action_count, 1, 1),
        forward_inputs=forward_inputs,
        curr_obs=curr_obs,
        next_obs=next_obs,
    )

