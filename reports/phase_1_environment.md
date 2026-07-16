# Phase 1 standard LIBERO environment

Date: 2026-07-13

## Result

Gate 1 PASS.

- Environment: `third_party/RLinf/.venv-libero`
- Python: 3.11.14
- PyTorch: 2.8.0+cu128
- Torch CUDA runtime: 12.8
- torchvision: 0.23.0+cu128
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition
- Compute capability: 12.0 (queried through PyTorch)
- RLinf: 0.3.0 editable install
- Ray: 2.56.0
- LIBERO: 0.1.0 editable install from the recorded RLinf fork
- MuJoCo: 3.9.0
- LeRobot: recorded Python-3.11-compatible SmolVLA revision
- LIBERO demonstrations: `/mnt/public/datasets/LIBERO/libero/datasets`

## Verification evidence

- CUDA availability: PASS
- FP32, FP16 and BF16 matrix kernels: PASS
- SDPA forward/backward: PASS
- BF16 autocast backward and AdamW step: PASS
- checkpoint save/load: PASS
- RLinf, Ray, LIBERO and MuJoCo imports: PASS
- SmolVLA config and policy imports: PASS
- `pip check`: no broken requirements
- EGL offscreen LIBERO reset: PASS
- RGB observation: `(128, 128, 3)`
- Five zero-action environment steps: PASS
- Render artifact: `outputs/phase_1/libero_egl.png`

## Installer discrepancy and resolution

RLinf's help lists `libero` as a supported env target, but its env-only
dispatcher has no `libero` case. The official installer therefore completed
the base RLinf/torch environment and then exited. The same installer-defined
steps were applied explicitly: common embodied requirements, editable LIBERO
installation, and `mujoco<=3.9.0`.

The public LIBERO directory is not writable and contains generated egg-info,
so code is installed from a fixed checkout under the venv while the 24 GB
demonstration dataset remains in the shared location. Paths are isolated in
`configs/libero/config.yaml` rather than modifying the user's global
`~/.libero/config.yaml`.

FlashAttention is intentionally absent; PyTorch SDPA is the selected initial
backend. LIBERO-plus remains reserved for its required second venv.
