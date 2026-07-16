"""Project-local compatibility layer for RLinf episode collection."""

from __future__ import annotations

from typing import Any

from rlinf.data.lerobot_writer import LeRobotDatasetWriter
from rlinf.envs.wrappers import CollectEpisode


class CompatibleLeRobotDatasetWriter(LeRobotDatasetWriter):
    """Bridge RLinf's frame format to LeRobot's explicit ``task`` argument."""

    def add_episode(self, episode_data: list[dict[str, Any]]) -> None:
        if self.dataset is None:
            raise RuntimeError("Dataset not created. Call create() first.")
        if not episode_data:
            self.logger.warning("Empty episode_data provided, skipping.")
            return
        for frame_data in episode_data:
            task = str(frame_data.get("task", "unknown task"))
            frame = {key: value for key, value in frame_data.items() if key != "task"}
            self.dataset.add_frame(frame, task=task)
        self.dataset.save_episode()
        self.logger.info(
            "Saved episode with %d frames, task: %r",
            len(episode_data),
            episode_data[0].get("task", "N/A"),
        )


class QVGMEpisodeCollector(CollectEpisode):
    """Use the compatible writer without modifying the RLinf checkout."""

    def _write_lerobot_episode(self, ep_data: dict) -> None:
        with self._lerobot_lock:
            if self._lerobot_writer is None:
                self._lerobot_writer = CompatibleLeRobotDatasetWriter()
            writer = self._ensure_lerobot_writer(ep_data)
            writer.add_episode(ep_data)
            self._episodes_written += 1

