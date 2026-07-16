#!/usr/bin/env python3
"""Cache frozen SmolVLA prefix states and aligned H-step Q-VGM transitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from smolvla_qvgm_rlinf.data.chunk_transition import build_chunk_transitions
from smolvla_qvgm_rlinf.data.collected_episode_adapter import load_collected_episode
from smolvla_qvgm_rlinf.data.feature_cache import (
    episode_reference_chunks,
    next_reference_chunks,
    next_aligned_chunks,
    normalization_manifest,
    observation_indices,
    processor_manifest,
    sha256_file,
    sha256_json,
    sha256_tensor,
)
from smolvla_qvgm_rlinf.models.checkpoint import load_smolvla_checkpoint
from smolvla_qvgm_rlinf.models.prefix_features import (
    FrozenSmolVLAPrefixExtractor,
    PrefixFeatureConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("checkpoints/smolvla_libero_task0/public_recipe_20k/checkpoint-final/pretrained_model"),
    )
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--feature-dim", type=int, default=512)
    parser.add_argument("--projection-seed", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def observation_batch(observations: list[dict], device: str) -> dict:
    def images(key: str) -> torch.Tensor:
        value = torch.stack([torch.as_tensor(obs[key]) for obs in observations])
        if value.shape[-1] == 3:
            value = value.permute(0, 3, 1, 2)
        value = value.contiguous().float()
        return value.div_(255.0) if value.max() > 1 else value

    return {
        "observation.state": torch.stack([torch.as_tensor(obs["states"]) for obs in observations])
        .float()
        .to(device),
        "observation.images.agentview": images("main_images").to(device),
        "observation.images.wrist": images("wrist_images").to(device),
        "task": [obs["task_descriptions"] for obs in observations],
    }


@torch.inference_mode()
def extract_episode_features(
    extractor: FrozenSmolVLAPrefixExtractor,
    observations: list[dict],
    *,
    batch_size: int,
    device: str,
) -> torch.Tensor:
    output = []
    dtype = next(extractor.policy.parameters()).dtype
    for start in range(0, len(observations), batch_size):
        batch = observation_batch(observations[start : start + batch_size], device)
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=device.startswith("cuda")):
            output.append(extractor(batch).cpu())
    return torch.cat(output)


def main() -> None:
    args = parse_args()
    if args.horizon <= 0 or args.batch_size <= 0:
        raise ValueError("horizon and batch size must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "feature_cache.pt"
    manifest_path = args.output_dir / "feature_cache_manifest.json"
    extractor_path = args.output_dir / "feature_extractor.pt"
    existing = [path for path in (cache_path, manifest_path, extractor_path) if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"feature cache already exists: {existing}")

    paths = sorted(args.pickle_dir.glob("*.pkl"))
    if not paths:
        raise FileNotFoundError(f"no pickle episodes found in {args.pickle_dir}")
    checkpoint = args.model_path.resolve()
    policy = load_smolvla_checkpoint(checkpoint, device=args.device, dtype=torch.bfloat16)
    config = PrefixFeatureConfig(
        output_dim=args.feature_dim, projection_seed=args.projection_seed
    )
    extractor = FrozenSmolVLAPrefixExtractor(policy, config).to(args.device).eval()

    batches: list[dict[str, torch.Tensor]] = []
    episode_records = []
    for path in paths:
        episode = load_collected_episode(path)
        transitions = build_chunk_transitions(episode, horizon=args.horizon, gamma=args.gamma)
        all_features = extract_episode_features(
            extractor,
            episode["observations"],
            batch_size=args.batch_size,
            device=args.device,
        )
        length = len(episode["actions"])
        current_indices, next_indices = observation_indices(length, horizon=args.horizon)
        reference, reference_mask = episode_reference_chunks(episode, horizon=args.horizon)
        next_reference, next_reference_mask = next_reference_chunks(
            reference, reference_mask, horizon=args.horizon
        )
        next_action, next_action_mask = next_aligned_chunks(
            transitions.action_chunk, transitions.action_mask, horizon=args.horizon
        )
        batches.append(
            {
                "z_state": all_features[current_indices],
                "proprio": transitions.proprio,
                "ref_chunk": reference,
                "ref_chunk_mask": reference_mask,
                "action_chunk_executed": transitions.action_chunk,
                "action_mask": transitions.action_mask,
                "reward": transitions.chunk_reward,
                "next_z_state": all_features[next_indices],
                "next_proprio": transitions.next_proprio,
                "next_ref_chunk": next_reference,
                "next_ref_chunk_mask": next_reference_mask,
                "next_action_chunk_executed": next_action,
                "next_action_mask": next_action_mask,
                "done": transitions.done,
                "bootstrap_mask": transitions.bootstrap_mask,
                "discount": transitions.discount,
                "mc_return": transitions.mc_return,
            }
        )
        episode_records.append(
            {
                "file": str(path.resolve()),
                "transitions": length,
                "success": bool(episode["success"]),
                "task_reset_state_id": episode.get("qvgm_metadata", {}).get("task_reset_state_id"),
            }
        )
        print(f"cached {path.name}: {length} transitions", flush=True)

    cache = {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}
    if not all(torch.isfinite(value).all() for value in cache.values() if value.is_floating_point()):
        raise RuntimeError("feature cache contains non-finite values")
    torch.save(cache, cache_path)
    torch.save(
        {"config": extractor.config_dict, "projection": extractor.projection.detach().cpu()},
        extractor_path,
    )

    checkpoint_assets = {
        name: sha256_file(checkpoint / name) for name in ("config.json", "model.safetensors")
    }
    manifest = {
        "schema_version": 1,
        "checkpoint": {
            "path": str(checkpoint),
            "asset_sha256": checkpoint_assets,
            "combined_sha256": sha256_json(checkpoint_assets),
        },
        "processor": processor_manifest(policy),
        "normalization": normalization_manifest(policy),
        "feature_extractor": {
            **extractor.config_dict,
            "projection_sha256": sha256_tensor(extractor.projection),
            "artifact": str(extractor_path.resolve()),
        },
        "transition_config": {"horizon": args.horizon, "gamma": args.gamma},
        "episodes": episode_records,
        "transitions": int(cache["z_state"].shape[0]),
        "shapes": {key: list(value.shape) for key, value in cache.items()},
        "cache": str(cache_path.resolve()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
