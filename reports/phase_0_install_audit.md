# Phase 0 installation audit

Date: 2026-07-13

## Host

- GPUs: 2 x NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB each
- Driver: 580.159.03
- System Python: 3.14.6 (not used)
- Environment Python: 3.11.14

## RLinf installer

- Commit: `ed71c6868e29772c15d001511865ef5831e469ca`
- Script: `third_party/RLinf/requirements/install.sh`
- Model targets: openvla, openvla-oft, openpi, gr00t variants, dexbotic,
  starvla, lingbotvla, dreamzero, qwen3_vl, abot_m0.
- Relevant env targets: maniskill_libero, libero, liberopro, liberoplus.
- Default Python: 3.11.14; custom venv is supported with `--venv`.
- Repository default overrides are torch 2.6.0, torchvision 0.21.0,
  torchaudio 2.6.0 and torchcodec 0.2.
- `--torch 2.8.0` rewrites these to torch 2.8.0, torchvision 0.23.0 and
  torchaudio 2.8.0 and relaxes torchcodec to >=0.5 during resolution.
- NVIDIA defaults to `UV_TORCH_BACKEND=auto`; this project explicitly uses
  `UV_TORCH_BACKEND=cu128` so all torch-family wheels come from the official
  CUDA 12.8 backend.
- FlashAttention is optional and is skipped for the initial SDPA baseline.
- RLinf pins LeRobot to commit `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`.
- Standard LIBERO is installed from `https://github.com/RLinf/LIBERO.git`, or
  an existing checkout selected by `LIBERO_PATH`.
- LIBERO-plus is installed from `https://github.com/RLinf/LIBERO-plus.git` and
  must use its own environment because its `libero` package can conflict.

## Downgrade risks

- The repository defaults would downgrade torch unless `--torch 2.8.0` is
  provided.
- Model-specific git packages may have their own torch constraints; they are
  deliberately excluded from this first environment-only installation.
- FlashAttention source/wheel compatibility is not required for the SDPA
  baseline and will not control the torch version.
- Subsequent installs must use `constraints/torch-cu128.txt` and verify torch
  immediately afterward.

## Selected command

```bash
cd third_party/RLinf
LIBERO_PATH=/mnt/public/datasets/LIBERO \
UV_TORCH_BACKEND=cu128 \
bash requirements/install.sh embodied \
  --env libero \
  --python 3.11.14 \
  --torch 2.8.0 \
  --venv .venv-libero \
  --install-rlinf \
  --no-flash-attn \
  --no-root
```

This establishes the standard LIBERO/RLinf environment without installing a
large baseline policy. A model bundle can be added only after torch, CUDA,
RLinf, LIBERO and EGL pass verification.

## Fallback

If resolution installs the wrong CUDA build, force reinstall the official
cu128 trio, then reinstall RLinf with `--no-deps` and rerun all checks:

```bash
uv pip install --reinstall torch==2.8.0 torchvision==0.23.0 \
  torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e . --no-deps
```

## Gate 0

PASS by construction only after runtime verification confirms torch >=2.8.0
and torch CUDA runtime >=12.8. Installation may proceed with the selected
command; Gate 1 remains pending.
