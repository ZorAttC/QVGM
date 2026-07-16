# Phase 3 SmolVLA checkpoint and code map

Date: 2026-07-14

## Gate 3 result

PASS. The pinned `lerobot/smolvla_base` checkpoint independently completes:

```text
2 RGB views + language + 8D state -> [1, 50, 7] action chunk
```

BF16 training forward, mean loss, backward, Euler inference, finite output,
and gradient propagation all passed on the RTX PRO 6000 Blackwell before any
RLinf adapter was introduced.

## Fixed artifacts

- LeRobot code: `d0521189b1a5e8b98d345fb9390896502e377621`
- Checkpoint repo: `lerobot/smolvla_base`
- Checkpoint revision: `c83c3163b8ca9b7e67c509fffd9121e66cb96205`
- Checkpoint path: `checkpoints/smolvla_base`
- Weight size: 906,712,520 bytes
- Weight SHA256: `7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb`
- Exact manifest: `checkpoints/smolvla_base/REVISION.json`
- Downloader: `scripts/download_smolvla.py`

## Policy and configuration

| Item | Exact location | Contract |
|---|---|---|
| Config | `configuration_smolvla.py:27`, `SmolVLAConfig` | Default chunk 50; internal state/action width 32; 10 Euler steps |
| Policy | `modeling_smolvla.py:322`, `SmolVLAPolicy` | LeRobot policy wrapper, normalization and action queue |
| Core model | `modeling_smolvla.py:584`, `VLAFlowMatching` | Prefix VLM plus flow action expert |
| VLM/expert | `smolvlm_with_expert.py:62`, `SmolVLMWithExpertModel` | SmolVLM2 vision-language prefix and smaller LM expert |
| Processor | `SmolVLAPolicy.__init__` and `prepare_language` | SmolVLM2 AutoProcessor tokenizer; newline terminated prompts |

Checkpoint-native features are three 256×256 cameras, 6D state and 6D action.
The model itself pads state/action to 32D, so the LIBERO smoke configuration
uses two 256×256 cameras, 8D state and 7D action without changing learned
projection shapes. Identity state/action statistics are used only for the
shape/gradient smoke test; task-specific LIBERO statistics belong to SFT and
the adapter stage.

## Input preprocessing

### Images

`SmolVLAPolicy.prepare_images`, `modeling_smolvla.py:456`:

- input per view: `[B, 3, H, W]`, values in `[0, 1]`;
- selects the last observation when a temporal dimension exists;
- resizes with padding to 512×512 by checkpoint config;
- maps pixels to `[-1, 1]`;
- returns a list of image tensors and `[B]` boolean view masks.

Smoke input: two `[1, 3, 256, 256]` views.

### Language

`SmolVLAPolicy.prepare_language`, `modeling_smolvla.py:498`:

- accepts `batch["task"]` as string or list;
- appends a newline when absent;
- right-pads/tokenizes to 48 tokens for this checkpoint;
- returns token IDs and boolean attention mask `[B, 48]`.

### State and action

- `prepare_state`, `modeling_smolvla.py:549`: `[B, 8] -> [B, 32]`.
- `prepare_action`, `modeling_smolvla.py:555`: `[B, 50, 7] -> [B, 50, 32]`.
- `state_proj`, line 625: 32D state to VLM hidden width.
- `action_in_proj`, line 628: 32D noisy action to expert hidden width.
- `action_out_proj`, line 629: expert hidden width to 32D velocity.
- public action output is sliced back to 7D.

Normalization is implemented by `Normalize`/`Unnormalize`. Checkpoint mapping:
visual identity, state mean/std and action mean/std.

## Prefix features

`VLAFlowMatching.embed_prefix`, `modeling_smolvla.py:668`:

1. each view is embedded by the SmolVLM SigLIP image tower;
2. language tokens are embedded by the VLM language embedding;
3. projected state is appended as the last prefix token;
4. image/language attention segment is marked 0, state is marked 1;
5. embeddings, padding masks and segment masks are returned.

This method is the primary first-version source for compact prefix/RLT-like
features. The RLinf adapter should expose it without duplicating the image or
language processors.

## Flow training convention

`VLAFlowMatching.forward`, `modeling_smolvla.py:805`:

- actions/noise shape: `[B, 50, 32]`;
- noise: standard Gaussian float32 (`sample_noise`, line 653);
- time: beta(1.5, 1.0), mapped to `[0.001, 1.0]` (`sample_time`, line 663);
- interpolation: `x_t = t * noise + (1 - t) * action`;
- target velocity: `u_t = noise - action`;
- predicted velocity: `v_t = action_out_proj(expert_suffix)`;
- element loss: MSE with `reduction="none"`, `[B, 50, 32]`.

Therefore time 0 is clean/data and time 1 is noise. The learned vector field
points in the data→noise direction when evaluated at increasing time.

`SmolVLAPolicy.forward`, `modeling_smolvla.py:425`, optionally masks padded
action steps, removes dimensions beyond max action width, then performs the
final scalar reduction as `losses.mean()` at line 451.

## Inference convention

`VLAFlowMatching.sample_actions`, `modeling_smolvla.py:843`:

- begins from Gaussian noise at `t=1`;
- computes prefix KV cache once;
- uses `dt = -1 / num_steps`;
- calls `denoise_step` from time 1 toward 0;
- Euler update is `x_t += dt * v_t`;
- returns `[B, 50, 32]`, sliced by the policy/adapter to environment action dim.

`denoise_step`, line 884, is the exact velocity prediction interface required
by Q-VGM. It consumes prefix masks/cache, noisy actions and timestep and
returns `[B, 50, 32]` velocity.

## Trainable modules

Default checkpoint flags are:

- `freeze_vision_encoder=True`;
- `train_expert_only=True`;
- `train_state_proj=True`.

`SmolVLMWithExpertModel.set_requires_grad`, `smolvlm_with_expert.py:139`,
freezes the vision encoder and entire VLM for expert-only training. The action
expert remains trainable. `VLAFlowMatching.set_requires_grad`,
`modeling_smolvla.py:649`, separately controls `state_proj`. Action input,
time MLP and action output projections remain trainable.

## Independent smoke evidence

Command:

```bash
CUDA_VISIBLE_DEVICES=0 \
third_party/RLinf/.venv-libero/bin/python scripts/inspect_smolvla.py \
  --checkpoint checkpoints/smolvla_base \
  --output outputs/phase_3/smoke_metrics.json
```

Observed:

- dtype: BF16;
- two RGB views;
- state: `[1, 8]`;
- training action: `[1, 50, 7]`;
- inferred action chunk: `[1, 50, 7]`, all finite;
- loss: 1.20499, finite;
- forward: 0.576 s;
- inference (10 Euler steps): 0.147 s;
- peak allocated VRAM: 1,132.8 MiB;
- 155 trainable parameter tensors received gradients;
- gradient norms: 0.00206 to 2.25.

Structured evidence: `outputs/phase_3/smoke_metrics.json`.

## Compatibility notes

The pinned checkpoint config contains five obsolete Hub publication fields
(`push_to_hub`, `repo_id`, `private`, `tags`, `license`) absent from the pinned
code schema. The smoke loader ignores exactly these non-model fields.

The checkpoint stores normalization in separate processor files rather than
inside `model.safetensors`. The old helper's second strict load incorrectly
requires normalization buffers. The smoke loader supplies explicit 8D/7D
statistics and loads model weights with `strict=False`, asserting that only the
six expected normalization buffers are missing and that no weight is
unexpected.

These compatibility rules should be centralized in the forthcoming RLinf
SmolVLA loader rather than modifying the checkpoint.
