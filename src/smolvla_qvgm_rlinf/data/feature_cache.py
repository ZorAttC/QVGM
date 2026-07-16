"""Alignment and hashing utilities for the Phase 9 Q-VGM feature cache."""

from __future__ import annotations

import hashlib
import json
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
        chunks.append(chunk[:horizon])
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
