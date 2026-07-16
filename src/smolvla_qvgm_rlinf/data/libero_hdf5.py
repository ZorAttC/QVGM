"""Single-task LIBERO HDF5 dataset with SmolVLA action chunks."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def _demo_names(handle: h5py.File) -> list[str]:
    return sorted(handle["data"], key=lambda name: int(name.split("_")[-1]))


def compute_libero_hdf5_stats(path: str | Path) -> dict[str, dict[str, torch.Tensor]]:
    """Compute state/action mean and std over one LIBERO task file."""
    states, actions = [], []
    with h5py.File(path, "r") as handle:
        for name in _demo_names(handle):
            demo = handle["data"][name]
            obs = demo["obs"]
            states.append(
                np.concatenate((obs["ee_pos"][:], obs["ee_ori"][:], obs["gripper_states"][:]), axis=-1)
            )
            actions.append(demo["actions"][:])
    output = {}
    for key, values in (("observation.state", states), ("action", actions)):
        array = np.concatenate(values).astype(np.float32)
        output[key] = {
            "mean": torch.from_numpy(array.mean(axis=0)),
            "std": torch.from_numpy(np.maximum(array.std(axis=0), 1e-6)),
        }
    return output


class LiberoHDF5TaskDataset(Dataset):
    """Read one standard LIBERO task and construct fixed 50-step action chunks."""

    def __init__(self, path: str | Path, task: str, chunk_size: int = 50):
        self.path = Path(path)
        self.task = task
        self.chunk_size = int(chunk_size)
        self._handle: h5py.File | None = None
        self.samples: list[tuple[str, int, int]] = []
        with h5py.File(self.path, "r") as handle:
            for name in _demo_names(handle):
                length = int(handle["data"][name]["actions"].shape[0])
                self.samples.extend((name, frame, length) for frame in range(length))

    def __len__(self) -> int:
        return len(self.samples)

    def _file(self) -> h5py.File:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return self._handle

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        name, frame, length = self.samples[index]
        demo = self._file()["data"][name]
        obs = demo["obs"]
        state = np.concatenate(
            (obs["ee_pos"][frame], obs["ee_ori"][frame], obs["gripper_states"][frame])
        ).astype(np.float32)
        end = min(frame + self.chunk_size, length)
        action = demo["actions"][frame:end].astype(np.float32)
        valid = len(action)
        if valid < self.chunk_size:
            action = np.concatenate((action, np.repeat(action[-1:], self.chunk_size - valid, axis=0)))
        padding = np.arange(self.chunk_size) >= valid

        def image(key: str) -> torch.Tensor:
            # HDF5 demonstrations are already stored in dataset orientation and RGB order.
            array = np.asarray(obs[key][frame])
            return torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255.0)

        return {
            "observation.state": torch.from_numpy(state),
            "observation.images.agentview": image("agentview_rgb"),
            "observation.images.wrist": image("eye_in_hand_rgb"),
            "action": torch.from_numpy(action),
            "actions_id_pad": torch.from_numpy(padding),
            "task": self.task,
        }
