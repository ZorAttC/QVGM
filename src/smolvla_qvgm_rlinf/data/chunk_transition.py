"""Episode-local action-chunk transitions used by the Q-VGM critic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class ChunkTransitions:
    """A batch of transitions built from exactly one episode."""

    proprio: torch.Tensor
    action_chunk: torch.Tensor
    action_mask: torch.Tensor
    chunk_reward: torch.Tensor
    next_proprio: torch.Tensor
    next_action_chunk: torch.Tensor
    next_action_mask: torch.Tensor
    done: torch.Tensor
    bootstrap_mask: torch.Tensor
    discount: torch.Tensor
    mc_return: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        return dict(vars(self))


def _tensor(values: list[Any], dtype: torch.dtype) -> torch.Tensor:
    return torch.stack([torch.as_tensor(np.asarray(value)) for value in values]).to(dtype)


def _padded_chunks(actions: torch.Tensor, starts: torch.Tensor, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    length, action_dim = actions.shape
    offsets = torch.arange(horizon)
    indices = starts[:, None] + offsets[None, :]
    mask = indices < length
    safe_indices = indices.clamp(max=max(length - 1, 0))
    if length == 0:
        return torch.zeros(len(starts), horizon, action_dim), mask
    return actions[safe_indices], mask


def build_chunk_transitions(
    episode: dict[str, Any], *, horizon: int = 5, gamma: float = 0.99
) -> ChunkTransitions:
    """Build padded H-step transitions without crossing an episode boundary."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    actions = _tensor(episode["actions"], torch.float32)
    length = actions.shape[0]
    if length == 0:
        raise ValueError("episode contains no actions")
    observations = episode["observations"]
    if len(observations) != length + 1:
        raise ValueError("episode observations are not state aligned")

    rewards = _tensor(episode["rewards"][1:], torch.float32).reshape(length)
    terminations = _tensor(episode["terminated"][1:], torch.bool).reshape(length)
    truncations = _tensor(episode["truncated"][1:], torch.bool).reshape(length)
    step_dones = torch.logical_or(terminations, truncations)
    proprio_all = _tensor([obs["states"] for obs in observations], torch.float32)

    starts = torch.arange(length)
    action_chunk, action_mask = _padded_chunks(actions, starts, horizon)
    next_starts = starts + horizon
    next_action_chunk, next_action_mask = _padded_chunks(actions, next_starts, horizon)
    next_indices = next_starts.clamp(max=length)
    next_proprio = proprio_all[next_indices]

    offsets = torch.arange(horizon)
    reward_indices = starts[:, None] + offsets[None, :]
    reward_mask = reward_indices < length
    safe_reward_indices = reward_indices.clamp(max=length - 1)
    weights = torch.pow(torch.tensor(gamma, dtype=torch.float32), offsets)
    chunk_reward = (rewards[safe_reward_indices] * reward_mask * weights).sum(dim=1, keepdim=True)

    done_in_chunk = (step_dones[safe_reward_indices] & reward_mask).any(dim=1)
    reaches_boundary = next_starts >= length
    done = torch.logical_or(done_in_chunk, reaches_boundary).unsqueeze(1)
    bootstrap_mask = (~done).to(torch.float32)
    valid_steps = reward_mask.sum(dim=1)
    discount = torch.pow(torch.tensor(gamma, dtype=torch.float32), valid_steps).unsqueeze(1)

    mc_return = torch.empty_like(rewards)
    running = torch.tensor(0.0)
    for index in range(length - 1, -1, -1):
        running = rewards[index] + gamma * running * (~step_dones[index])
        mc_return[index] = running

    return ChunkTransitions(
        proprio=proprio_all[:-1],
        action_chunk=action_chunk,
        action_mask=action_mask,
        chunk_reward=chunk_reward,
        next_proprio=next_proprio,
        next_action_chunk=next_action_chunk,
        next_action_mask=next_action_mask,
        done=done,
        bootstrap_mask=bootstrap_mask,
        discount=discount,
        mc_return=mc_return.unsqueeze(1),
    )


def concatenate_chunk_transitions(transitions: list[ChunkTransitions]) -> dict[str, torch.Tensor]:
    """Concatenate independently-built episode transitions along batch dimension."""
    if not transitions:
        raise ValueError("at least one episode is required")
    return {
        key: torch.cat([transition.as_dict()[key] for transition in transitions])
        for key in transitions[0].as_dict()
    }

