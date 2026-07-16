from pathlib import Path

import h5py
import numpy as np

from smolvla_qvgm_rlinf.data import LiberoHDF5TaskDataset


def test_hdf5_dataset_pads_action_chunks(tmp_path: Path):
    path = tmp_path / "demo.hdf5"
    with h5py.File(path, "w") as handle:
        demo = handle.create_group("data/demo_0")
        obs = demo.create_group("obs")
        obs.create_dataset("ee_pos", data=np.zeros((2, 3)))
        obs.create_dataset("ee_ori", data=np.zeros((2, 3)))
        obs.create_dataset("gripper_states", data=np.zeros((2, 2)))
        obs.create_dataset("agentview_rgb", data=np.zeros((2, 4, 5, 3), dtype=np.uint8))
        obs.create_dataset("eye_in_hand_rgb", data=np.zeros((2, 4, 5, 3), dtype=np.uint8))
        demo.create_dataset("actions", data=np.array([[1] * 7, [2] * 7], dtype=np.float32))
    dataset = LiberoHDF5TaskDataset(path, "task", chunk_size=3)
    sample = dataset[1]
    assert sample["observation.state"].shape == (8,)
    assert sample["action"].shape == (3, 7)
    np.testing.assert_array_equal(sample["actions_id_pad"], [False, True, True])
    np.testing.assert_array_equal(sample["action"][1], sample["action"][0])
