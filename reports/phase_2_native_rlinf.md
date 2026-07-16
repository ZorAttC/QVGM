# Phase 2 PI0.5 + RLinf LIBERO baseline

Date: 2026-07-14

## Result

PASS: one LIBERO-Spatial task, two fixed-seed episodes, two successes, and two
videos. This smoke test uses RLinf's bundled OpenPI policy loader and LIBERO
evaluation conventions in a single-process evaluator. It validates the native
model/environment/action path; it does not yet claim Ray multi-worker coverage.

## Model

- Source checkpoint: `/mnt/public/models/pi_series/pi05_libero`
- Source format: JAX Orbax
- Model: PI0.5, LIBERO-specific SFT
- Conversion: RLinf `convert_openpi_jax_to_python.py`
- Converted checkpoint: `checkpoints/pi05_libero_pytorch/model.safetensors`
- Converted weight size: 7,233,650,408 bytes
- Normalization asset: `physical-intelligence/libero/norm_stats.json`
- OpenPI revision: `c5dc4b9296a1a4739bf52828f28a579f12dce763`
- Torch compatibility metadata patch: `reports/openpi_torch_compatibility.md`

## Protocol

- Suite: `libero_spatial`
- Task ID: 0
- Instruction: `pick up the black bowl between the plate and the ramekin and place it on the plate`
- Seed: 7
- Episodes: 2, using initial-state indices 0 and 1
- Maximum policy steps: 220, after 10 stabilization steps
- Denoising steps: 3
- Replan/action chunk: 5
- Render resolution: 256 x 256

## Metrics

- Success: 2/2 (100%)
- Episode 0: reward 1.0, success at step 87
- Episode 1: reward 1.0, success at step 117
- Model load: 25.84 s
- Peak allocated VRAM: 7,412.92 MiB
- Warm episode mean inference: 31.3 ms per action chunk
- Warm episode end-to-end throughput: 64.8 simulator steps/s

Episode 0 includes initial TorchInductor compilation and autotuning, so its
4.81 steps/s and 1.07 s mean inference time are not steady-state figures.
Blackwell rejected several oversized autotuning candidates due to shared-memory
limits, then selected valid kernels; inference completed normally.

## Artifacts

- `outputs/phase_2/native_rlinf_episode_0.mp4`
- `outputs/phase_2/native_rlinf_episode_1.mp4`
- `outputs/phase_2/metrics.json`
- Runner: `scripts/run_pi05_libero_smoke.py`

Both MP4 files were reopened and decoded after creation. Full structured
metrics are authoritative in `outputs/phase_2/metrics.json`.

## Environment integrity

- PyTorch remains `2.8.0+cu128`
- Torch CUDA runtime remains 12.8
- Blackwell compute capability remains 12.0
- Blackwell kernel verification passes after OpenPI installation
- `pip check` reports no broken requirements
- SmolVLA and OpenPI imports coexist in the same venv
