# AGENTS.md

Guidance for coding agents and for the people who direct them. It is tool-agnostic. Read it
before changing code, data layouts or configs.
Task recipes live in [docs/agent_recipes/](docs/agent_recipes/README.md).

## What this repository is

`galaxy-counter` is the code release for the paper "Learning What's Real: Disentangling Signal
and Measurement Artifacts in Multi-Sensor Data, with Applications to Astrophysics"
([arXiv:2604.09787](https://arxiv.org/abs/2604.09787); BibTeX in [README.md](README.md#citation),
metadata in [CITATION.cff](CITATION.cff)). A conditional flow-matching model
with two image encoders learns, without labels, one latent for the observed object ("physics")
and one for how an instrument saw it ("instrument": PSF, noise, depth). The paper uses paired
HSC and Legacy Survey galaxy stamps; the code works for any two instruments that observe
overlapping sets of objects.

## Mental model

The model generates the image of an object as seen by one instrument. It gets two inputs:

| Input (code name) | Shape | Encoder | What it can tell the model |
|---|---|---|---|
| `target` (`x_1`) | (B, C, H, W) | none: it is what gets generated | |
| `samegal` | (B, C, H, W) | `encoder_1`, "physics" | the **same object** seen by the **other** instrument |
| `sameins` | (B, k, C, H, W) | `encoder_2`, "instrument" | **k other objects** seen by the **same** instrument under the same conditions (nearby on the sky) |
| `masks` | (B, k) bool | | True = real neighbour, False = padding |

Why the split works: what the object looks like is shared across instruments, and only
`encoder_1` sees this object. How the target instrument saw this patch of sky is shared across
neighbours, and only `encoder_2` sees images taken under those conditions. So the cheapest way
to predict the target is to route object information through `encoder_1` and condition
information through `encoder_2`. The split is encouraged by the task, not enforced by a loss.
Check it with probes, always against an untrained model of the same architecture.

What each latent should contain after training:

- **physics latent** (`encoder_1`): size, shape, flux, colour, redshift, stellar mass. The two
  views of one object (one per instrument) should land close together.
- **instrument latent** (`encoder_2`): PSF size, depth, noise, number of exposures, and which
  instrument took the image. Little about the object itself.

Pieces (all in `src/galaxy_counter/models/flow_matching.py`):

- `ResNetEncoder`: timm ResNet-18 (`features_only`), the layer4 map, a 1x1 conv to
  `cross_attention_dim` = D. Output (B, S, D) with S = ceil(H/32)^2 tokens: 1 token at 32 px,
  4 (2x2) at 48 or 64 px, 9 at 96 px. Paper: S = 4, D = 16, so 64 numbers per image ("flat").
- Conditioning sequence: `encoder_1` tokens (B, S, D) concatenated with `encoder_2` tokens of all
  k neighbours (B, k*S, D), giving (B, (1+k)*S, D). Tokens of padded neighbours are multiplied
  by 0 (they keep their positions in the sequence).
- `UNet2DConditionModel` (diffusers) with 4 levels, every block a cross-attention block. It
  predicts the velocity.
- Loss (`compute_loss`): `x_t = (1-t)*x_0 + t*x_1`, `x_0 ~ N(0, I)`, `t ~ U(0, 1)`, target
  velocity `x_1 - x_0`, MSE. Optional Sinkhorn loss (geomloss) between `encoder_1` embeddings
  of `target` and of `samegal`, weighted by `lambda_geometric` (0 in the paper).
- Sampling (`sample`): Euler integration of the velocity from Gaussian noise, `num_steps`
  steps (default `num_integration_steps`).

Training samples: an **anchor** is an object with both views and at least one neighbour per
instrument. The dataset at position `i` uses instrument A (`survey_names[0]`, `hsc` in the paper)
as the target when `i` is even and instrument B when `i` is odd. Each anchor is therefore trained
in one direction only.

## Repository map

| Path | What is there |
|---|---|
| `src/galaxy_counter/models/flow_matching.py` | `ResNetEncoder`, `ConditionalFlowMatchingModule` (forward, loss, sampling, validation hooks, optimiser), `load_checkpoint` |
| `src/galaxy_counter/models/double_train_fm_neighbors.py` | alias of `flow_matching.py` for old imports |
| `src/galaxy_counter/training/train.py` | config-driven training CLI: `DEFAULTS`, `load_config`, `build_datasets`, `build_model`, `main` |
| `src/galaxy_counter/data/generic.py` | any two instruments: `GenericNeighborsDataset`, `GenericPairsDataset`, `save_generic_h5`, `compute_norm_stats`, `check_generic_h5` (`--check` CLI) |
| `src/galaxy_counter/data/neighbor_index.py` | `sky_neighbors` (sky kNN within a radius), `group_neighbors` (same exposure/night/tile) |
| `src/galaxy_counter/data/synthetic.py` | toy surveys: `write_generic_h5`, `write_hsc_legacy_h5` (CLI) |
| `src/galaxy_counter/data/neighbors.py` | HSC x Legacy datasets (`NeighborsDataset`, `NeighborsDatasetRawRAM`, `NeighborsPrecomputedDataset`, `NeighborsSimpleDataset`), `collate_neighbors`, `simple_collate`, `preprocess_raw_image` |
| `src/galaxy_counter/data/preprocessing.py`, `transforms.py`, `normalization.py` | HSC/Legacy crop, clamp, zeropoint, arcsinh; `zoom_legacy_image`; `NORM_DICT` |
| `src/galaxy_counter/data/paired.py` | paired preprocessed 48x48 file for evaluation (`HSCLegacyDatasetZoom`) |
| `src/galaxy_counter/data/shards_save.py`, `shards_merge.py` | pre-bake batches into HDF5 shards, merge into train/val virtual datasets |
| `src/galaxy_counter/downstream/embed.py`, `probe.py` | `load_model`, `encode`, `embed_generic_dataset`; `r2_probe`, `probe_table` |
| `src/galaxy_counter/downstream/umap_latents.py` | latent UMAP maps and pair distance ratio: CLI, plus `latent_umaps`, `plot_latent_umaps`, `pair_distance_ratio`, `embed_hsc_legacy` |
| `src/galaxy_counter/downstream/prepare_embeddings.py`, `train_probes.py`, `plot_r2.py` | HSC x Legacy development evaluation pipeline |
| `src/galaxy_counter/downstream/prepare_pixel_baseline.py`, `train_probes_pixel_baseline.py` | pixel-statistics baseline for the HSC x Legacy instrument probes |
| `src/galaxy_counter/retrieval/` | latent kNN search: `build_latents`, `search`, `plot_query` |
| `src/galaxy_counter/baselines/contrastive/` | contrastive dual-encoder baseline (train, embed, probe, search) |
| `src/galaxy_counter/paths.py` | data path resolution; `python -m galaxy_counter.paths` prints it |
| `src/galaxy_counter/viz.py` | plotting helpers: `to_rgb`, `show_row`, `moment_radius` |
| `configs/` | `train_paper.yaml`, `train_toy.yaml`, `paths.example.yaml` |
| `scripts/` | shell wrappers and `slurm_train.sbatch` |
| `tests/` | CPU test suite on toy data (`conftest.py` writes tiny toy files) |
| `notebooks/` | `01_quickstart`, `02_architecture_tour`, `03_bring_your_own_data`, `04_pretrained_hsc_legacy` |
| `experiments/` | research scripts kept for reference; not maintained, not tested ([experiments/README.md](experiments/README.md)) |

Human-facing docs: [architecture](docs/architecture.md), [training](docs/training.md),
[data formats](docs/data_format.md), [evaluation](docs/evaluation.md),
[adapting to new data](docs/adapting_to_new_data.md), and a file-by-file
[codebase tour](docs/codebase_tour.md).

Old module names: the package was reorganised in December 2026, and older scripts and notes
use the old paths. The main ones: `neighbors.py` -> `data/neighbors.py`; `data.py` ->
`data/paired.py`, `data/transforms.py`, `data/normalization.py`;
`preprocessing/image_preprocessing.py` -> `data/preprocessing.py`;
`models/double_train_fm_neighbors.py` -> `models/flow_matching.py`;
`train/neighbours_train.py` -> `training/train.py`; `downstream/prepare_all.py` ->
`downstream/prepare_embeddings.py`; `downstream/predict_all.py` -> `downstream/train_probes.py`;
`downstream/makeplot_v2.py` -> `downstream/plot_r2.py`; `neighbor_search/*` -> `retrieval/*`;
`baseline/*` -> `baselines/contrastive/*`. Full table in the
[codebase tour](docs/codebase_tour.md#package-history-old-to-new-module-paths).

## Setup

```bash
pip install -e ".[dev]"     # package + pytest; ".[all]" adds umap-learn, wandb, geomloss, jupyter
cp configs/paths.example.yaml configs/paths.yaml   # only for the HSC x Legacy files
python -m galaxy_counter.paths                     # what each path key resolves to
```

Without an install, prefix commands with `PYTHONPATH=src`. Run everything from the repository
root: the configs and tests use relative paths. Path keys resolve in this order: environment
variable `GALAXY_COUNTER_<KEY>`, then `configs/paths.yaml` (git-ignored), then the built-in default.

## Verify after every change

Run these before you report a change as done. None of them needs a GPU or real data.

```bash
# 1. the CPU test suite (a few minutes on 4 cores)
pytest -q

# 2. every config you touched resolves (unknown keys are errors)
python -m galaxy_counter.training.train --config configs/train_toy.yaml --dry-run
python -m galaxy_counter.training.train --config configs/train_paper.yaml --dry-run

# 3. a data file in the generic layout passes the checker (exit status 1 on any error)
python -m galaxy_counter.data.synthetic --out outputs/toy/toy_survey.h5
python -m galaxy_counter.data.generic --check outputs/toy/toy_survey.h5

# 4. a smoke train on the toy survey, with one validation pass before training
python -m galaxy_counter.training.train --config configs/train_toy.yaml \
    --set run.name=toy-smoke --set trainer.num_steps=20 --set trainer.accelerator=cpu \
    --set trainer.val_check_interval=20 --set trainer.checkpoint_every_n_steps=20 \
    --set trainer.num_sanity_val_steps=1
```

With the default `checkpoint_dir`, the smoke run ends with
`outputs/checkpoints/toy-smoke/<timestamp>/checkpoints/latest-step=20.ckpt` and a `config.yaml`
next to `checkpoints/`. For a change aimed at your own data, repeat steps 2 to 4 with your
config and file. The full toy config (300 steps) takes several minutes on 4 CPU cores and
about 2 GB of RAM; it is a smoke test of the pipeline, too short to expect the latents to
separate. On a shared login node, run training (even the smoke run) in a batch or
interactive job if the site asks for that.

## Invariants and contracts

Do not break these. Some are checked by tests; breaking the others often fails silently.

1. **Batch tuple.** Training batches are `(target, samegal, sameins, masks, metadata)` with
   shapes (B, C, H, W), (B, C, H, W), (B, k, C, H, W), (B, k) bool, and a list of B dicts.
   `target` and `sameins` come from the same instrument; `samegal` is the same object through
   the other instrument. A 4-tuple without `masks` is accepted (all neighbours count as real).
2. **Mask semantics.** True = real neighbour. Padded slots are all-zero images after the real
   ones (`collate_neighbors` pads at the end). Their tokens are zeroed before cross-attention
   (`tests/test_model.py::test_padded_neighbours_are_ignored`). In training mode the padded
   images still enter the encoders' BatchNorm statistics, so keep them zero.
3. **Anchor parity.** Even dataset positions use instrument A as the target, odd positions
   instrument B (`tests/test_data.py`). Shuffle in the DataLoader or `random_split`, never by
   reordering inside the dataset. Pre-baked shards freeze the parity at bake time.
4. **Neighbour indices.** `neighbor_idx_a[i]` lists rows that have an A image, never `i` itself;
   -1 is padding. The same for B. `check_generic_h5` enforces this.
5. **Survey names.** `model.survey_names` must equal the `metadata["anchor_survey"]` strings,
   in the order (A, B). With `survey_names: null` (default) the CLI takes them from the dataset.
   A mismatch does not crash: per-survey metrics become NaN and the validation UMAP is skipped.
6. **Normalisation.** Evaluation inputs must be normalised exactly as training inputs. HSC x
   Legacy: `preprocess_raw_image` (or `HSCLegacyDatasetZoom` for the paired file; not
   `HSCLegacyDataset`, which skips the Legacy zoom). Generic: the same `norm` dict (a run with
   `data.norm: auto` records the measured values in its `config.yaml`), or
   `compute_norm_stats(path)` with default arguments on the same file. Wrong normalisation
   gives embeddings without any error. Generic images must also be stored range-compressed
   (arcsinh or similar), because the dataset applies nothing but `(x - mean) / std`.
7. **Image geometry.** Both instruments give the same C, H and W; `in_channels = cond_channels = C`;
   `image_size = H`, divisible by 8. `model_channels` is a multiple of 32 (GroupNorm with 32
   groups). `channel_mult` has exactly 4 entries (4 hard-coded UNet levels).
   `concat_conditioning=True` raises.
8. **Learning-rate schedules.** The default is `cosine` (constructor and CLI). `lr_schedule='paper'`
   reproduces the published runs, quirk included (see gotchas). Keep it as it is: it exists for
   reproducibility and `tests/test_model.py::test_lr_schedules` pins it.
9. **Checkpoint loading.** `load_checkpoint` loads the state dict strictly (`strict=True` by
   default) and raises on research hyperparameters that select a variant this package does
   not implement. Do not loosen it to make a checkpoint load. A new constructor argument
   needs a default that reproduces the old behaviour, because old checkpoints do not store it.
10. **Paper defaults.** Do not change `configs/train_paper.yaml`, `DEFAULTS` in
    `training/train.py`, constructor defaults, `NORM_DICT`, `BAND_CENTER_MAX`, the Legacy zoom
    factor (0.64) or the untrained model in `prepare_embeddings.py` without saying so. Add new
    options as new keys whose default keeps the current behaviour.
11. **Config keys.** Unknown keys are errors. A new model argument is only settable from YAML
    after you add it to `DEFAULTS["model"]` (`tests/test_training_cli.py`).
12. **No data in git.** `.gitignore` excludes `*.h5`, `*.ckpt`, `outputs/` and `configs/paths.yaml`.
    Keep it that way.

## Where to make each kind of change

| Task | Files to touch | Check with |
|---|---|---|
| Train on a new instrument pair | none in `src/`: a data-writing script of your own, a generic HDF5, `configs/train_<name>.yaml` | `--check`, `--dry-run`, smoke train |
| Other image size or bands | the data file and `model.in_channels`, `cond_channels`, `image_size` | `--check`, smoke train with `num_sanity_val_steps=1` |
| Other definition of "same conditions" | your writer (`group_neighbors`, `sky_neighbors`) or `data/neighbor_index.py` | `tests/test_data.py`, `--check` |
| New dataset class or `data.mode` | `data/<name>.py`, `build_datasets` in `training/train.py` | `tests/test_data.py`, `tests/test_training_cli.py` |
| New model option | constructor in `models/flow_matching.py` + `DEFAULTS["model"]` | `tests/test_model.py`, `tests/test_training_cli.py`, `--dry-run` |
| Encoder change | `ResNetEncoder`; check `load_checkpoint` still loads old checkpoints | `tests/test_model.py` |
| Loss change | `compute_loss` (and its logging in `training_step`) | `tests/test_model.py` |
| New LR schedule | `configure_optimizers` and the allowed list in `__init__` | `tests/test_model.py::test_lr_schedules` (add a case) |
| Probe targets, generic data | none: add `(N,)` numeric columns to the HDF5 | `probe_table` on toy data |
| Probe targets, HSC x Legacy | target lists in `downstream/prepare_embeddings.py`, `TASKS` in `train_probes.py` | re-run `train_probes` |
| Latent maps / pair distance ratio | none for a new checkpoint or generic file: run `python -m galaxy_counter.downstream.umap_latents`; to change the figure or the metric, `downstream/umap_latents.py` | `tests/test_downstream.py::test_latent_umap_figure`; the CLI on a toy checkpoint (`--layout generic --data outputs/toy/toy_survey.h5`) |
| Evaluation pipeline (untrained / random baselines, probe CSV) | `downstream/prepare_embeddings.py`, `downstream/train_probes.py` | `tests/test_downstream.py` (`test_probe_variants_read_their_own_embeddings`, `test_untrained_twin_is_seeded_and_matches_architecture`) |
| Continue a stopped run | none: `--set run.resume_from=<run dir>/checkpoints/latest-step=N.ckpt`, same config | training continues from step N in a new run directory |
| New path key | `KEYS` in `paths.py`, `configs/paths.example.yaml` | `tests/test_paths.py` |
| Cluster job | a copy of `scripts/slurm_train.sbatch` | `--dry-run` on the login node, a short job |

## Encoder initialisation (`zero_init_last`)

timm builds ResNets with `zero_init_last=True`. This zeroes the last BatchNorm of every residual
branch, so each residual block initially passes on only its shortcut. An untrained encoder is
then effectively a stem convolution plus strided 1x1 convolutions that sample a sparse grid of
input pixels. With 32x32 inputs the single output token initially "looks at" a corner of the
stamp; at 48x48 the 2x2 tokens sit at offsets. Training has to grow the residual branches before
an encoder sees the whole stamp. This matters most for small models, short runs, and
untrained baselines (an untrained encoder with the default is a sparse pixel sampler, not a
generic random CNN).

The switch is the config key `model.encoder_zero_init_last` (the constructor argument of the
same name): `true` (default) is the paper behaviour; `false` starts with all residual branches
active, e.g. `--set model.encoder_zero_init_last=false`. `configs/train_toy.yaml` sets `false`
(its 32 px stamps give one token); `configs/train_paper.yaml` keeps `true`. Checkpoints that
do not store the key (the paper checkpoints) load with `true`. An untrained twin built from
`model.hparams`, and the one `prepare_embeddings` builds, copies the trained model's setting.
The contrastive baseline always uses the timm default. Report which setting you used.

Measured effect of the switch:

On the toy survey (32 px stamps, one token per image; 3000 steps, batch 32, lr 1e-4, cosine
schedule, `lambda_geometric` 0; held-out MLP probe R² on the instrument-A view of 1000 objects):

| | `true` (default) | `false` |
|---|---|---|
| untrained physics latent: size / flux / colour | -0.03 / -0.09 / -0.18 | 0.53 / 0.92 / 0.58 |
| trained physics latent: size / flux / axis ratio / colour | 0.75 / 0.98 / 0.77 / 0.99 | 0.76 / 0.97 / 0.80 / 0.98 |
| noise level left in the trained physics latent | 0.37 | 0.10 |
| trained instrument latent: noise level | 0.95 | 0.97 |
| physics pair distance ratio (trained) | 0.32 | 0.26 |

Both settings learn the physics latent about equally well: training grows the residual
branches, so the paper default works. `false` leaves less instrument information in the
physics latent, and it changes the *untrained* baseline completely: with `true` an untrained
32 px encoder sees only a 6x6 corner of the stamp and carries almost nothing, so always build
the untrained twin with the same setting as the trained model. The effect on the HSC x Legacy
model has not been measured; the paper used `true`. (In the same tests, lr 3e-4 diverged with
either setting, and `lambda_geometric` 0.3 made the physics latent lose information.)

## Known gotchas

- **`lr_schedule: paper`.** `CosineAnnealingLR(T_max=trainer.max_epochs)` with step-based
  training (`max_epochs = -1`) makes the learning rate alternate between `lr` and 0 at every
  epoch boundary: about half of the optimizer steps apply no update, with a period of one epoch
  (so it depends on dataset size, batch size and GPU count). Use it only to reproduce the
  published checkpoints.
  `cosine` and `linear` anneal over `max_steps`, per step; `constant` has no scheduler.
- **YAML floats.** Write `1.0e-4`, not `1e-4`: PyYAML reads `1e-4` as a string (also in `--set`).
- **Constructor defaults are not the paper model.** `ConditionalFlowMatchingModule()` defaults
  to `image_size=64`, `cross_attention_dim=256` and `num_integration_steps=500`. The paper values are in `configs/train_paper.yaml`.
- **Generic `norm: auto`** is measured at start-up, printed as `[data] measured normalization`
  and written into the run's `config.yaml` as `{name: [mean, std]}`. Reuse those numbers if you
  evaluate on another file.
- **Range compression.** The generic dataset only normalises. Store images range-compressed
  (`s * arcsinh(x / s)`: linear below the softening `s`, logarithmic above; the toy writer uses
  `s = 0.1` and records it in the file attribute `asinh_softening`). With linear fluxes, bright cores reach tens of
  standard deviations and training is unstable.
- **Pre-baked shards** fix normalisation, `max_neighbors` and parity at bake time, and
  `data.mode: precomputed` loads the whole file into RAM in every GPU process. `random_neighbors`
  works only in `generic` mode.
- **Validation figures** show the first 3 channels as RGB; with 1 or 2 channels the last
  channel is repeated for display.
- **32 px or less** gives one token per image, and BatchNorm on a 1x1 map needs at least 2
  images per call in training mode (`Expected more than 1 value per channel when training`).
- **Per-survey NaN logs** (`train/loss_generative_<name>`, `val/mse_<name>`) mean a batch had no
  anchor from that instrument. Harmless unless they are always NaN (see invariant 5).
- **`val/loss` vs `val/mse`.** `val/loss` is the noisy training objective and picks the `best`
  checkpoint. `val/mse` compares full samples with targets over the central `min(48, H)` square.
- **Run directories.** One per run: `<checkpoint_dir>/<run.name>/<YYYY-MM-DD_HHMMSS>/` (a
  suffix `_1`, `_2`, ... if it exists), or `job<SLURM_JOB_ID>.<step>` when `srun` starts one
  task per GPU. Only rank 0 writes `config.yaml`.
- **Resuming.** `run.resume_from` restores weights, optimiser, step count and LR schedule from a
  checkpoint and writes to a new run directory. Keep the config the same, in particular
  `trainer.num_steps`: the restored schedule keeps the original run length, so raising
  `num_steps` on resume does not stretch the cosine; after the original end the LR climbs
  back up.
- **`trainer.devices: -1` or `auto`** counts the visible GPUs; the step scaling and the DDP
  strategy use that count. On a CPU use `devices: 1`.
- **`prepare_embeddings` untrained baseline** has the checkpoint's own hyperparameters, is
  seeded with `--seed` (default 42) and sets `lambda_geometric=0`. geomloss is needed only to
  train with `lambda_geometric > 0` or to load a checkpoint trained that way
  (`load_checkpoint(path, lambda_geometric=0.0)` avoids it).
- **HSC x Legacy specifics.** HSC has 5 bands (g, r, i, z, y; zeropoint 27); the y band is
  dropped after preprocessing. Legacy has 4 (g, r, i, z; nanomaggies). Legacy stamps are zoomed
  (centre 64% upsampled back) to match the HSC field of view. `NORM_DICT` holds 48 px statistics
  (and 96 px ones); `preprocess_raw_image` uses the 48 px ones whatever the crop size.
- **Evaluation caveat.** This repo's downstream pipeline is the earlier development pipeline
  (8,192-galaxy paired subset, PROVABGS x Legacy, 4,096 neighbours-file objects). The paper's
  final table came from a later evaluation on 5,469 cross-matched galaxies in the research
  code. Do not claim this repo reproduces that table.
- **Not distributed.** The paper checkpoints and the ~600 GB HSC x Legacy neighbours file are
  available from the authors on request. Tests and the toy configs need neither.
- **Checkpoints are pickles.** `load_checkpoint` uses `torch.load(weights_only=False)`: load only
  files you trust.

## Prompt template

Paste this into your agent and fill in the blanks.

```text
I want to apply the galaxy-counter method (two encoders conditioning a flow-matching model, one
for the object, one for the instrument) to my own data. Read AGENTS.md and
docs/agent_recipes/new_instrument_pair.md first. Then write a short plan and wait for my OK
before editing files.

Instruments
- Instrument A: <name>; channels/bands: <...>; pixel scale: <...>; flux units: <...>
- Instrument B: <name>; channels/bands: <...>; pixel scale: <...>; flux units: <...>
- Common format I want: <C> channels, <H> x <H> pixels (H divisible by 8)
- How bands map between instruments, or which to drop/pad: <...>

Objects
- Seen by both: <number>; only by A: <number>; only by B: <number>
- Files and how A and B are matched: <paths, formats, ID columns, match radius>
- Known problems in the images: <NaNs, masks, saturation, artefacts>

"Same observing conditions"
- Two images share conditions when: <within X deg on the sky / same exposure / same night / same detector / ...>
- Columns that hold this: <ra, dec / exposure_id / ...>

Labels for probes (numeric columns)
- Physical properties: <...>
- Observing conditions: <...>

Compute
- Where I can run: <laptop CPU / 1 GPU (type, memory) / SLURM cluster: partition, GPUs per node, time limit>
- Rules: <e.g. nothing heavy on login nodes>; budget: <GPU hours or steps>

Goal: <probes on the two latents / counterfactual re-observation / retrieval / anomaly search>
Constraints: keep src/ unchanged unless needed and explain any change; keep the paper defaults;
new config in configs/train_<name>.yaml; data-preparation code in <directory>.
Deliverables: data-preparation script, generic HDF5 with a clean --check report, config,
smoke-train output, the full training command, and an evaluation script that compares probes on
both latents with an untrained model of the same architecture.
```

## Recipes

| Recipe | Use it to |
|---|---|
| [new_instrument_pair](docs/agent_recipes/new_instrument_pair.md) | go from two sets of images to a trained, probed model |
| [change_image_size_or_bands](docs/agent_recipes/change_image_size_or_bands.md) | change H, C, token count or normalisation |
| [add_probe_targets](docs/agent_recipes/add_probe_targets.md) | add labels to the probes (generic and HSC x Legacy) |
| [run_ablations](docs/agent_recipes/run_ablations.md) | random neighbours, geometric loss, LR schedule, k, encoder init, baselines |
| [use_pretrained_checkpoint](docs/agent_recipes/use_pretrained_checkpoint.md) | load a checkpoint, embed, draw latent maps (`umap_latents`), sample, re-observe |
| [cluster_training](docs/agent_recipes/cluster_training.md) | shards, SLURM, multi-GPU, checkpoints, resuming |
| [debug_training](docs/agent_recipes/debug_training.md) | diagnose a run that fails or does not learn |
