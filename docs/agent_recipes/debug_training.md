# Recipe: debug a training run

**Goal.** Find out why a run crashes, produces NaNs, runs slowly, or trains without learning
useful latents, and fix the cause rather than the symptom.

**Inputs needed.** The run directory (`<checkpoint_dir>/<run.name>/<stamp>/`: `config.yaml`,
`checkpoints/`, `figures/`, `logs/version_0/metrics.csv` with `logger.kind: csv`), the job's
stdout, and the data file.

## First steps, always

1. Re-resolve the config: `python -m galaxy_counter.training.train --config <cfg> --dry-run`.
2. Check the data: `python -m galaxy_counter.data.generic --check <file>` (generic layout).
3. Reproduce small: the smoke train of [AGENTS.md](../../AGENTS.md#verify-after-every-change)
   with your config, `--set trainer.num_sanity_val_steps=1` (validation before training) and
   `--set trainer.precision=32-true`.
4. Read the metrics:
   ```python
   import pandas as pd
   m = pd.read_csv("<run_dir>/logs/version_0/metrics.csv")
   print(m.filter(like="train/loss").dropna(how="all").tail())
   print(m[["step", "val/loss", "val/mse"]].dropna().tail())
   ```
   Training keys carry `_step` / `_epoch` suffixes (`train/loss_step`); validation keys do not.

## Metrics and figures

| Name | Meaning |
|---|---|
| `train/loss`, `val/loss` | flow-matching MSE (plus `lambda_geometric` x Sinkhorn); random `t` and noise make it noisy; `val/loss` picks the `best` checkpoint |
| `train/loss_generative_<name>`, `val/loss_generative_<name>` | the same loss for anchors of one instrument |
| `train/loss_geom_total` | the Sinkhorn term (0 when `lambda_geometric` is 0) |
| `val/mse`, `val/mse_32`, `val/mse_<name>` | full Euler samples vs targets on a cached validation batch, central `min(48, H)` and `min(32, H)` squares |

Validation figures go to `figures/` (to W&B instead for the grids when `logger.kind: wandb`):
`val_sample_grid_step<N>.png` and `val_sample_grid_row_scaled_step<N>.png`, with columns
SameGal (the other instrument's view) | SameIns (1st neighbour) | Target | 5 samples | their
mean. Samples should show the SameGal object with the Target's sharpness and noise. Samples that
ignore the object point to a weak physics path; samples with the wrong blur or noise to a weak
instrument path. `umap_latent_space_step<N>.png` has one UMAP per token plus a combined one, for
both encoders: survey colours should mix for encoder 1 and separate for encoder 2.

## Symptoms

| Symptom | Likely cause | What to do |
|---|---|---|
| `TypeError: '<=' not supported between instances of 'float' and 'str'` when training starts | learning rate read as a string (`1e-4` in YAML or `--set`) | write `1.0e-4` |
| loss flat from the start | images far from mean 0 / std 1 | check normalisation (generic: the `[data] measured normalization` line, also recorded as `data.norm` in `config.yaml`) |
| loss spikes, NaN, or samples dominated by a few bright pixels | images stored in linear flux units: after normalisation bright cores sit tens of std above the sky | store range-compressed images (`s * arcsinh(x / s)`; the toy writer uses `s = 0.1`), see [adapting_to_new_data.md](../adapting_to_new_data.md#2-common-format-and-preprocessing) |
| loss plateaus in steps of one epoch | `lr_schedule: paper` (LR is 0 every other epoch) | expected for `paper`; use `cosine` for new runs |
| loss goes down, latents weak | too few steps; encoders start as sparse pixel samplers (`zero_init_last`, see [AGENTS.md](../../AGENTS.md#encoder-initialisation-zero_init_last)); 1 token at 32 px; neighbours that do not share conditions | train longer, compare probes with an untrained twin, try `--set model.encoder_zero_init_last=false`, check the neighbour definition |
| NaN loss | NaN/inf pixels (preprocessing does not remove them), overflow in `bf16-mixed`, too high `lr` | fix the data (`--check` flags NaN/inf in a sample of 256 rows per instrument); try `32-true`; set `trainer.gradient_clip_val`; lower `lr` |
| `train/loss_generative_<name>` or `val/mse_<name>` NaN | a batch had no anchor of that instrument (small batches; the epoch mean then shows NaN too) | harmless if `train/loss` is finite |
| per-survey metrics always NaN, no UMAP figure | `model.survey_names` differ from `metadata["anchor_survey"]` | leave `survey_names: null`, or match the file's `survey_names` attribute in order (A, B) |
| `val/loss` and `val/mse` disagree | they measure different things | watch both; `val/mse` is the reconstruction quality |
| `ValueError: num_channels must be divisible by num_groups` | `model_channels` not a multiple of 32 | 32, 64, 128, ... |
| `ValueError` that `block_out_channels` and `down_block_types` differ in number | `channel_mult` without 4 entries | use 4 entries |
| shape or channel error at the first step | `in_channels` / `cond_channels` differ from the data | match `C` from `--check` |
| shape error at the first validation | `image_size` differs from the data | match `H`; use `num_sanity_val_steps=1` to see it early |
| `Expected more than 1 value per channel when training` | `H <= 32` and a batch of 1 | `batch_size >= 2` |
| `KeyError: unknown config key` | typo, or a constructor argument missing from `DEFAULTS["model"]` | the message lists valid keys |
| `ModuleNotFoundError` naming `geomloss` or `wandb` | optional extra missing | `pip install -e ".[geometric]"` or `".[wandb]"`; or `lambda_geometric: 0`, `logger.kind: csv` |
| GPU out of memory in training | `batch_size x max_neighbors` images through `encoder_2`, large `H` or `model_channels` | lower `batch_size` or `max_neighbors`; `bf16-mixed` |
| out of memory or very slow at validation | `num_mse_images` samples drawn at once, each with `num_integration_steps` Euler steps | lower `num_mse_images`, `num_integration_steps`, `limit_val_batches`; `num_umap_batches: 0` |
| host RAM exhausted | `precomputed` (or `neighbors_ram`) loads the data once per GPU process | more `--mem`, fewer processes, or the lazy `neighbors` / `generic` modes |
| slow steps, idle GPU | random reads from a large HDF5 | `data.num_workers > 0` for `generic` / `neighbors`; pre-bake shards ([cluster_training.md](cluster_training.md)); keep image datasets uncompressed |
| `[UMAP] Error generating UMAP visualization` | `umap-learn` missing | training continues; install `viz` or set `num_umap_batches: 0` |
| run restarted from step 0 after a time limit | `run.resume_from` not set | `--set run.resume_from=<run dir>/checkpoints/latest-step=N.ckpt` with the same config ([cluster_training.md](cluster_training.md#checkpoints-and-resuming)) |
| LR rises again late in a resumed run | `trainer.num_steps` raised on resume; the restored schedule keeps the original length | resume with the original `num_steps` |

## Checking that the latents separate

The loss says how well the model generates, not whether the latents are disentangled. Probe
both latents against an untrained model of the same architecture
([add_probe_targets.md](add_probe_targets.md)), and run
`python -m galaxy_counter.downstream.umap_latents --checkpoint <ckpt> --data <file>` for the
pair distance ratio (physics latent well below 1). If physics properties leak into the
instrument latent or the reverse, try the controls in [run_ablations.md](run_ablations.md):
random neighbours, fewer neighbours, or the encoder-init switch.

## How to verify a fix

- The smoke train passes its sanity validation and writes `latest-step=*.ckpt`.
- `pytest -q` still passes if you touched `src/`.
- In the real run, `val/mse` falls and the sample grids improve between validations.
