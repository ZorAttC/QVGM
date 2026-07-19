"""Alignment and hashing utilities for the Phase 9 Q-VGM feature cache."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch


def sha256_file(path: str | Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def sha256_tensor(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def normalization_manifest(policy: torch.nn.Module) -> dict[str, Any]:
    """Hash the normalization buffers actually active in the loaded policy."""
    tensors = {
        key: value.detach().cpu().float()
        for key, value in policy.state_dict().items()
        if key.startswith(("normalize_inputs.", "normalize_targets.", "unnormalize_outputs."))
    }
    serializable = {
        key: {"shape": list(value.shape), "values": value.tolist()} for key, value in sorted(tensors.items())
    }
    return {"sha256": sha256_json(serializable), "buffers": serializable}


def processor_manifest(policy: torch.nn.Module) -> dict[str, Any]:
    """Hash tokenizer semantics instead of transient Hugging Face cache paths."""
    tokenizer = policy.language_tokenizer
    payload = {
        "class": tokenizer.__class__.__name__,
        "vocab": sorted(tokenizer.get_vocab().items()),
        "special_tokens_map": tokenizer.special_tokens_map,
        "init_kwargs": tokenizer.init_kwargs,
    }
    return {"sha256": sha256_json(payload), "class": payload["class"], "vocab_size": len(payload["vocab"])}


def episode_reference_chunks(
    episode: dict[str, Any], *, horizon: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rollout-time reference chunks and validity, one per action step."""
    chunks = []
    for info in episode["infos"][1:]:
        if "predicted_action_chunk" not in info:
            raise KeyError("episode info is missing predicted_action_chunk")
        chunk = torch.as_tensor(np.asarray(info["predicted_action_chunk"]), dtype=torch.float32)
        if chunk.ndim != 2:
            raise ValueError("predicted_action_chunk must be [K,D]")
        # The adapter clips the sampled SmolVLA chunk before LIBERO executes
        # it. Keep cached references in that same clean normalized action
        # domain so offline guidance and deployment optimize identical inputs.
        chunks.append(chunk[:horizon].clamp(-1.0, 1.0))
    reference = torch.stack(chunks)
    if reference.shape[1] < horizon:
        missing = horizon - reference.shape[1]
        reference = torch.cat(
            [reference, torch.zeros(reference.shape[0], missing, reference.shape[2])], dim=1
        )
    mask = torch.arange(horizon)[None, :] < torch.tensor(
        [min(horizon, len(np.asarray(info["predicted_action_chunk"]))) for info in episode["infos"][1:]]
    )[:, None]
    return reference, mask


def next_reference_chunks(
    reference: torch.Tensor, reference_mask: torch.Tensor, *, horizon: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align reference chunks with the state reached after an H-step transition."""
    length = reference.shape[0]
    indices = torch.arange(length) + horizon
    valid = indices < length
    safe = indices.clamp(max=length - 1)
    output = reference[safe].clone()
    mask = reference_mask[safe].clone() & valid[:, None]
    output[~valid] = 0
    return output, mask


def next_aligned_chunks(
    chunks: torch.Tensor, chunk_mask: torch.Tensor, *, horizon: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align any per-transition chunk with the state at t + H."""
    return next_reference_chunks(chunks, chunk_mask, horizon=horizon)


def observation_indices(length: int, *, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    current = torch.arange(length)
    return current, (current + horizon).clamp(max=length)


def state_stratified_split(
    manifest: dict[str, Any], validation_states: set[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split cached transitions without leaking episodes from the same reset state.

    Returns train indices, validation indices, and a per-transition success label.
    Every manifest episode must carry ``task_reset_state_id`` so older caches fail
    closed instead of silently falling back to an episode-level split.
    """
    if not validation_states:
        raise ValueError("validation_states must be non-empty")

    train, validation, success = [], [], []
    observed_states: set[int] = set()
    offset = 0
    for episode in manifest["episodes"]:
        if episode.get("task_reset_state_id") is None:
            raise ValueError("manifest episode is missing task_reset_state_id")
        state_id = int(episode["task_reset_state_id"])
        observed_states.add(state_id)
        count = int(episode["transitions"])
        indices = torch.arange(offset, offset + count)
        (validation if state_id in validation_states else train).append(indices)
        success.append(torch.full((count,), bool(episode["success"]), dtype=torch.bool))
        offset += count

    missing = validation_states - observed_states
    if missing:
        raise ValueError(f"validation states are absent from manifest: {sorted(missing)}")
    if not train or not validation:
        raise ValueError("state split must leave non-empty train and validation sets")
    return torch.cat(train), torch.cat(validation), torch.cat(success)


def within_state_episode_split(
    manifest: dict[str, Any], validation_fraction: float = 1 / 3
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hold out the latest repeat IDs inside every reset state.

    This transductive split gives every reset state training support while keeping
    complete collection episodes and their flow seeds disjoint across train/validation.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0,1)")

    episodes_by_state: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for episode_index, episode in enumerate(manifest["episodes"]):
        if episode.get("task_reset_state_id") is None:
            raise ValueError("manifest episode is missing task_reset_state_id")
        if episode.get("repeat_id") is None:
            raise ValueError("manifest episode is missing repeat_id")
        key = (int(episode.get("task_id", -1)), int(episode["task_reset_state_id"]))
        episodes_by_state[key].append(
            (int(episode["repeat_id"]), episode_index)
        )

    validation_episode_indices: set[int] = set()
    for task_state, repeats in episodes_by_state.items():
        repeat_ids = [repeat_id for repeat_id, _ in repeats]
        if len(set(repeat_ids)) != len(repeat_ids):
            raise ValueError(f"duplicate repeat_id within task/reset state {task_state}")
        if len(repeats) < 2:
            raise ValueError(f"task/reset state {task_state} must contain at least two episodes")
        count = max(1, math.ceil(len(repeats) * validation_fraction))
        if count >= len(repeats):
            raise ValueError(
                f"validation split leaves no training episode for task/reset state {task_state}"
            )
        validation_episode_indices.update(index for _, index in sorted(repeats)[-count:])

    train, validation, success = [], [], []
    offset = 0
    for episode_index, episode in enumerate(manifest["episodes"]):
        count = int(episode["transitions"])
        indices = torch.arange(offset, offset + count)
        target = validation if episode_index in validation_episode_indices else train
        target.append(indices)
        success.append(torch.full((count,), bool(episode["success"]), dtype=torch.bool))
        offset += count
    return torch.cat(train), torch.cat(validation), torch.cat(success)
