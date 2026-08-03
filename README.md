# SmolVLA + Q-VGM on RLinf

## AMD / ROCm environment

For the tested AMD `gfx1100` setup, including installation, activation,
verification, and known compatibility notes, see
[`AMD_ROCM_ENVIRONMENT.md`](AMD_ROCM_ENVIRONMENT.md).

## Activate the standard LIBERO environment

```bash
source third_party/RLinf/.venv-libero/bin/activate
export LIBERO_CONFIG_PATH=/home/caoyuhao/QVGM/configs/libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

The installed environment uses Python 3.11.14, PyTorch 2.8.0+cu128, RLinf
0.3.0, the Python-3.11-compatible SmolVLA LeRobot revision recorded in
`third_party/REVISIONS.md`, and demonstrations in
`/mnt/public/datasets/LIBERO/libero/datasets`.

Verify the GPU stack with:

```bash
python scripts/verify_blackwell_torch.py
```
