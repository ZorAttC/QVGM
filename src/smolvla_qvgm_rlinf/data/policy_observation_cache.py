"""Memory-mappable raw observations aligned with a Q-VGM feature cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


POLICY_OBSERVATION_KEYS = (
    "main_images",
    "wrist_images",
    "states",
    "episode_index",
    "transition_index",
    "task_index",
    "reset_state_id",
)


def load_policy_observation_cache(
    cache: str | Path, *, mmap: bool = True
) -> dict[str, torch.Tensor]:
    payload = torch.load(
        Path(cache), map_location="cpu", weights_only=True, mmap=mmap
    )
    missing = set(POLICY_OBSERVATION_KEYS) - payload.keys()
    if missing:
        raise ValueError(f"policy observation cache is missing keys: {sorted(missing)}")
    count = len(payload["states"])
    if any(len(payload[key]) != count for key in POLICY_OBSERVATION_KEYS):
        raise ValueError("policy observation cache tensors have inconsistent lengths")
    if payload["main_images"].dtype != torch.uint8 or payload["wrist_images"].dtype != torch.uint8:
        raise ValueError("cached images must be uint8")
    return payload


def validate_policy_feature_alignment(
    observations: dict[str, torch.Tensor], features: dict[str, torch.Tensor]
) -> None:
    count = len(observations["states"])
    if len(features["z_state"]) != count or len(features["proprio"]) != count:
        raise ValueError("policy and feature cache transition counts do not match")
    if observations["states"].shape != features["proprio"].shape:
        raise ValueError("cached policy states and critic proprio shapes do not match")
    if not torch.equal(observations["states"].float(), features["proprio"].cpu().float()):
        max_error = (observations["states"].float() - features["proprio"].cpu().float()).abs().max()
        raise ValueError(f"policy/critic state alignment failed (max error {max_error.item():.3g})")


class QVGMPolicyObservationDataset(Dataset):
    """Join raw policy observations and frozen critic features by row index."""

    def __init__(
        self,
        observation_cache: str | Path,
        observation_manifest: str | Path,
        feature_cache: str | Path,
        *,
        validate_alignment: bool = True,
    ):
        self.observations = load_policy_observation_cache(observation_cache)
        self.features = torch.load(
            Path(feature_cache), map_location="cpu", weights_only=True, mmap=True
        )
        self.manifest: dict[str, Any] = json.loads(Path(observation_manifest).read_text())
        self.tasks = list(self.manifest["tasks"])
        if validate_alignment:
            validate_policy_feature_alignment(self.observations, self.features)

    def __len__(self) -> int:
        return len(self.observations["states"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        task_index = int(self.observations["task_index"][index])
        return {
            "observation.images.agentview": self.observations["main_images"][index],
            "observation.images.wrist": self.observations["wrist_images"][index],
            "observation.state": self.observations["states"][index],
            "task": self.tasks[task_index],
            "z_state": self.features["z_state"][index],
            "proprio": self.features["proprio"][index],
            "row_index": torch.tensor(index, dtype=torch.long),
            "reset_state_id": self.observations["reset_state_id"][index],
        }


def prepare_cached_policy_batch(batch: dict[str, Any], device: str | torch.device) -> dict[str, Any]:
    """Convert collated uint8 observations to the exact public SmolVLA input format."""
    output: dict[str, Any] = {}
    for key, value in batch.items():
        if key == "task":
            output[key] = list(value)
        elif key.startswith("observation.images."):
            tensor = value.to(device=device, non_blocking=True)
            if tensor.ndim != 4:
                raise ValueError(f"{key} must be [B,H,W,C] or [B,C,H,W]")
            if tensor.shape[-1] == 3:
                tensor = tensor.permute(0, 3, 1, 2)
            output[key] = tensor.contiguous().float().div_(255.0)
        elif torch.is_tensor(value):
            output[key] = value.to(device=device, non_blocking=True)
        else:
            output[key] = value
    return output
