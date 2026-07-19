"""LIBERO HDF5 datasets with SmolVLA action chunks."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def _demo_names(handle: h5py.File) -> list[str]:
    return sorted(handle["data"], key=lambda name: int(name.split("_")[-1]))


def compute_libero_hdf5_stats(
    path: str | Path | list[str | Path] | tuple[str | Path, ...],
) -> dict[str, dict[str, torch.Tensor]]:
    """Compute joint state/action statistics over one or more task files."""
    paths = [path] if isinstance(path, (str, Path)) else list(path)
    if not paths:
        raise ValueError("at least one LIBERO HDF5 path is required")
    states, actions = [], []
    for current_path in paths:
        with h5py.File(current_path, "r") as handle:
            for name in _demo_names(handle):
                demo = handle["data"][name]
                obs = demo["obs"]
                states.append(
                    np.concatenate(
                        (obs["ee_pos"][:], obs["ee_ori"][:], obs["gripper_states"][:]),
                        axis=-1,
                    )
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
            # LIBERO HDF5 stores raw MuJoCo camera images. RLinf rotates live
            # simulator observations by 180 degrees before policy inference;
            # apply the same transform here so SFT and rollout pixels share
            # one convention.
            array = np.ascontiguousarray(np.asarray(obs[key][frame])[::-1, ::-1])
            return torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255.0)

        return {
            "observation.state": torch.from_numpy(state),
            "observation.images.agentview": image("agentview_rgb"),
            "observation.images.wrist": image("eye_in_hand_rgb"),
            "action": torch.from_numpy(action),
            "actions_id_pad": torch.from_numpy(padding),
            "task": self.task,
        }


class LiberoHDF5MultiTaskDataset(Dataset):
    """Concatenate LIBERO task files while preserving task identity per frame."""

    def __init__(
        self,
        paths: list[str | Path] | tuple[str | Path, ...],
        tasks: list[str] | tuple[str, ...],
        chunk_size: int = 50,
    ):
        if len(paths) != len(tasks):
            raise ValueError("paths and tasks must have the same length")
        if not paths:
            raise ValueError("at least one task is required")
        self.paths = [Path(path) for path in paths]
        self.tasks = list(tasks)
        self.chunk_size = int(chunk_size)
        self.datasets = [
            LiberoHDF5TaskDataset(path, task, chunk_size=self.chunk_size)
            for path, task in zip(self.paths, self.tasks, strict=True)
        ]
        self.samples: list[tuple[int, int]] = []
        self.task_frame_counts = [len(dataset) for dataset in self.datasets]
        self.task_demo_counts = [
            len({name for name, _, _ in dataset.samples}) for dataset in self.datasets
        ]
        for task_index, dataset in enumerate(self.datasets):
            self.samples.extend((task_index, sample_index) for sample_index in range(len(dataset)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        task_index, sample_index = self.samples[index]
        return self.datasets[task_index][sample_index]

    def task_balanced_sample_weights(self) -> torch.Tensor:
        """Return weights that give every task equal sampling probability."""
        weights = torch.empty(len(self), dtype=torch.double)
        for index, (task_index, _) in enumerate(self.samples):
            weights[index] = 1.0 / self.task_frame_counts[task_index]
        return weights
