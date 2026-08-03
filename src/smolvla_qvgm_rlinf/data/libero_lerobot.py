"""LIBERO LeRobot v3.0 parquet datasets with SmolVLA action chunks.

The vendored LeRobot revision only understands dataset codebase ``v2.1``, while
the public ``lerobot/libero_*_image`` conversions ship ``v3.0`` (per-file
parquet shards plus a ``meta/episodes`` index).  This module reads those shards
directly and emits exactly the batch layout produced by
:class:`~smolvla_qvgm_rlinf.data.libero_hdf5.LiberoHDF5TaskDataset`, so both
data sources can drive the same SFT entry point.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset


AGENTVIEW_COLUMN = "observation.images.image"
WRIST_COLUMN = "observation.images.wrist_image"
EPISODE_COLUMNS = [
    "episode_index",
    "data/chunk_index",
    "data/file_index",
    "tasks",
    "length",
]


def _read_episode_index(root: Path) -> list[dict]:
    """Return one record per episode from ``meta/episodes``."""
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no meta/episodes parquet under {root}")
    records: list[dict] = []
    for file in files:
        table = pq.read_table(file, columns=EPISODE_COLUMNS)
        for row in table.to_pylist():
            records.append(
                {
                    "episode_index": int(row["episode_index"]),
                    "chunk_index": int(row["data/chunk_index"]),
                    "file_index": int(row["data/file_index"]),
                    "task": str(row["tasks"][0]),
                    "length": int(row["length"]),
                }
            )
    records.sort(key=lambda record: record["episode_index"])
    return records


def select_libero_lerobot_episodes(
    root: str | Path,
    task: str,
    *,
    num_episodes: int | None = None,
    episodes: list[int] | tuple[int, ...] | None = None,
) -> list[dict]:
    """Pick the episode records of one task, ordered by episode index."""
    root = Path(root).expanduser().resolve()
    records = [record for record in _read_episode_index(root) if record["task"] == task]
    if not records:
        available = sorted({record["task"] for record in _read_episode_index(root)})
        raise ValueError(f"task {task!r} not in {root}; available tasks: {available}")
    if episodes is not None:
        wanted = {int(index) for index in episodes}
        records = [record for record in records if record["episode_index"] in wanted]
        missing = wanted - {record["episode_index"] for record in records}
        if missing:
            raise ValueError(f"episodes {sorted(missing)} do not belong to task {task!r}")
    if num_episodes is not None:
        if len(records) < int(num_episodes):
            raise ValueError(
                f"task {task!r} has {len(records)} episodes, {int(num_episodes)} requested"
            )
        records = records[: int(num_episodes)]
    return records


def _load_episode_frames(root: Path, records: list[dict]) -> list[dict]:
    """Read the parquet shards backing ``records`` and group rows per episode."""
    columns = [
        AGENTVIEW_COLUMN,
        WRIST_COLUMN,
        "observation.state",
        "action",
        "episode_index",
        "frame_index",
    ]
    shards: dict[tuple[int, int], set[int]] = {}
    for record in records:
        key = (record["chunk_index"], record["file_index"])
        shards.setdefault(key, set()).add(record["episode_index"])

    frames: dict[int, dict] = {}
    for (chunk_index, file_index), wanted in sorted(shards.items()):
        path = root / "data" / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"missing data shard {path} (download incomplete?)")
        table = pq.read_table(path, columns=columns)
        mask = np.isin(np.asarray(table.column("episode_index")), sorted(wanted))
        rows = table.filter(pa.array(mask)).to_pylist()
        rows.sort(key=lambda row: (row["episode_index"], row["frame_index"]))
        for row in rows:
            episode = frames.setdefault(
                int(row["episode_index"]),
                {"agentview": [], "wrist": [], "state": [], "action": []},
            )
            episode["agentview"].append(row[AGENTVIEW_COLUMN]["bytes"])
            episode["wrist"].append(row[WRIST_COLUMN]["bytes"])
            episode["state"].append(row["observation.state"])
            episode["action"].append(row["action"])

    episodes = []
    for record in records:
        episode = frames[record["episode_index"]]
        state = np.asarray(episode["state"], dtype=np.float32)
        action = np.asarray(episode["action"], dtype=np.float32)
        if len(state) != record["length"]:
            raise ValueError(
                f"episode {record['episode_index']} has {len(state)} rows,"
                f" meta/episodes declares {record['length']}"
            )
        episodes.append(
            {
                "episode_index": record["episode_index"],
                "agentview": episode["agentview"],
                "wrist": episode["wrist"],
                "state": state,
                "action": action,
            }
        )
    return episodes


def _decode(payload: bytes) -> torch.Tensor:
    array = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
    return torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255.0)


class LiberoLeRobotTaskDataset(Dataset):
    """Read one task of a LeRobot v3.0 LIBERO dataset as fixed action chunks.

    The public conversion already stores dataset-oriented (180-degree rotated)
    pixels, so frames are used verbatim; ``LiberoHDF5TaskDataset`` applies that
    rotation itself because raw LIBERO HDF5 keeps the simulator orientation.
    """

    def __init__(
        self,
        root: str | Path,
        task: str,
        *,
        num_episodes: int | None = None,
        episodes: list[int] | tuple[int, ...] | None = None,
        chunk_size: int = 50,
    ):
        self.root = Path(root).expanduser().resolve()
        self.task = task
        self.chunk_size = int(chunk_size)
        self.records = select_libero_lerobot_episodes(
            self.root, task, num_episodes=num_episodes, episodes=episodes
        )
        self.episodes = _load_episode_frames(self.root, self.records)
        self.episode_indices = [episode["episode_index"] for episode in self.episodes]
        self.samples: list[tuple[int, int]] = []
        for position, episode in enumerate(self.episodes):
            self.samples.extend((position, frame) for frame in range(len(episode["action"])))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        position, frame = self.samples[index]
        episode = self.episodes[position]
        length = len(episode["action"])
        end = min(frame + self.chunk_size, length)
        action = episode["action"][frame:end]
        valid = len(action)
        if valid < self.chunk_size:
            action = np.concatenate((action, np.repeat(action[-1:], self.chunk_size - valid, axis=0)))
        padding = np.arange(self.chunk_size) >= valid
        return {
            "observation.state": torch.from_numpy(episode["state"][frame].copy()),
            "observation.images.agentview": _decode(episode["agentview"][frame]),
            "observation.images.wrist": _decode(episode["wrist"][frame]),
            "action": torch.from_numpy(np.ascontiguousarray(action)),
            "actions_id_pad": torch.from_numpy(padding),
            "task": self.task,
        }

    def dataset_stats(self) -> dict[str, dict[str, torch.Tensor]]:
        """State/action mean and std over the selected episodes."""
        output = {}
        for key, field in (("observation.state", "state"), ("action", "action")):
            array = np.concatenate([episode[field] for episode in self.episodes])
            output[key] = {
                "mean": torch.from_numpy(array.mean(axis=0)),
                "std": torch.from_numpy(np.maximum(array.std(axis=0), 1e-6).astype(np.float32)),
            }
        return output

    def summary(self) -> dict:
        return {
            "root": str(self.root),
            "task": self.task,
            "episodes": self.episode_indices,
            "num_episodes": len(self.episodes),
            "frames": len(self.samples),
            "chunk_size": self.chunk_size,
        }


def describe_libero_lerobot(root: str | Path) -> str:
    """Human-readable task/episode inventory, handy for config authoring."""
    root = Path(root).expanduser().resolve()
    counts: dict[str, int] = {}
    for record in _read_episode_index(root):
        counts[record["task"]] = counts.get(record["task"], 0) + 1
    return json.dumps(counts, indent=2, ensure_ascii=False)
