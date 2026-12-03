# Codebase tour

This page explains the repository file by file for a new maintainer: purpose, main classes and
functions, callers and command line of each module, then one training step and one evaluation
traced through the code. Start with the [README](../README.md). Details:
[architecture.md](architecture.md), [training.md](training.md), [evaluation.md](evaluation.md),
[data_format.md](data_format.md), [adapting_to_new_data.md](adapting_to_new_data.md).

Vocabulary. The **anchor** is one training example: an object whose image from one instrument is
the **target** to generate. `samegal` ("same galaxy") is the same object seen by the other
instrument; `sameins` ("same instrument") holds up to K other objects seen by the target's
instrument nearby on the sky, i.e. under the same observing conditions. `encoder_1` reads
`samegal` (the **physics** encoder); `encoder_2` reads `sameins` (the **instrument** encoder).

## Repository layout

```text
galaxy-counter/
  README.md, CITATION.cff, LICENSE   overview and quickstart, citation metadata, MIT licence
  AGENTS.md                          guide for coding agents (task recipes in docs/agent_recipes/)
  CLAUDE.md                          short pointer to AGENTS.md for agents that read CLAUDE.md
  pyproject.toml, requirements.txt   dependencies; extras: viz, wandb, geometric, notebooks, dev, all
  new_dataset_guide.md               stub pointing to docs/adapting_to_new_data.md
  configs/
    train_paper.yaml                 HSC x Legacy paper configuration (4 GPUs, pre-baked batches)
    train_toy.yaml                   toy survey on a CPU
    paths.example.yaml               template for configs/paths.yaml (git-ignored)
  data/metadata/                     row-map CSVs for the HSC x Legacy evaluation
  docs/                              documentation (this page)
  experiments/                       research scripts kept for provenance; not maintained or tested
  notebooks/                         01_quickstart, 02_architecture_tour,
                                     03_bring_your_own_data, 04_pretrained_hsc_legacy (.ipynb)
  scripts/                           shell wrappers for the CLIs, SLURM template
  src/galaxy_counter/
    paths.py  viz.py
    data/  models/  training/  downstream/  retrieval/  baselines/contrastive/
  tests/                             CPU test suite on toy data
  outputs/                           default output root (git-ignored, created on first use)
```

Command-line tools are modules run with `python -m galaxy_counter.<module>`; all but `paths`
and the contrastive training script take `argparse` flags (`--help`). `scripts/*.sh` are thin wrappers.

## Top-level modules

**`paths.py`**: the one place that says where data and outputs live. Each file is looked up by a
key. Order: environment variable `GALAXY_COUNTER_<KEY>`, then the YAML file (`$GALAXY_COUNTER_PATHS`,
else `./configs/paths.yaml`, else `configs/paths.yaml` in the checkout), then the default.
- `KEYS` (key -> description, default), `lookup` (value or None), `get` (value or an
  `<unset: ...>` placeholder, so module-level constants never fail at import), `require`
  (raises a `FileNotFoundError` naming the variable to set), `yaml_file`. The old YAML key
  `precomputed_neighbors_h5` is read as `precomputed_h5`.
- Used by nearly every CLI. CLI: `python -m galaxy_counter.paths` prints each key, source and status.

| Key | Default | Read by |
|---|---|---|
| `neighbors_h5` | none | `data.mode` neighbors/neighbors_ram/generic (when `data.path` is null), `shards_save`, `prepare_embeddings` (neighbors), `prepare_pixel_baseline`, `retrieval.*`, `umap_latents --layout hsc_legacy`, contrastive scripts |
| `precomputed_h5` | none | `data.mode: precomputed`, contrastive `train.py` and `check_batch.py` |
| `mmu_images_h5`, `mmu_metadata_h5` | none | `prepare_embeddings` (mmu, legacy_provabgs), contrastive `prepare_embeddings` |
| `provabgs_train_fits`, `provabgs_eval_fits` | none | `prepare_embeddings` (legacy_provabgs), contrastive `prepare_embeddings` |
| `hsc_provabgs_train_fits` | none | contrastive `prepare_embeddings` (hsc_provabgs) |
| `metadata_dir` | `<repo>/data/metadata` | both `prepare_embeddings` |
| `checkpoint_dir` | `./outputs/checkpoints` | `training.train`, contrastive `train.py` |
| `output_dir` | `./outputs` | default output folder of every evaluation and retrieval CLI |

**`viz.py`**: plotting helpers for the notebooks: `to_rgb` (three bands to a percentile-scaled
RGB array), `show_row`, `moment_radius` (flux-weighted RMS radius).

## `data/`: datasets, preprocessing, neighbour indices

**`data/neighbors.py`**: the HSC x Legacy training datasets, reading the raw neighbours HDF5
(`images_hsc`, `images_legacy`, `neighbor_idx_hsc/legacy`, `source_type`).
- `preprocess_raw_image(image, survey, crop_size, norm_dict)`: `preprocess_image_v2`, then the
  Legacy zoom, then `(x - mean) / std` with `NORM_DICT["hsc"]` or `NORM_DICT["legacy_zoom"]`.
- `NeighborsDataset`: anchors are rows with `source_type == 0` and at least one neighbour in
  each survey; opens the file lazily per worker; returns `(target, samegal, sameins, metadata)`
  with 4 channels (HSC y dropped). `NeighborsDatasetRawRAM`: same, raw arrays in RAM first.
- `collate_neighbors`: stacks items and zero-pads `sameins` to the largest K in the batch;
  returns `(targets, samegals, sameins, masks, metadata)`.
- `NeighborsPrecomputedDataset` + `simple_collate`: load pre-baked shards (or a VDS, an HDF5
  virtual dataset) fully into RAM; items are already padded and carry their mask.
  `plot_option2_first_batch` plots one such batch for debugging.
- `NeighborsSimpleDataset`: both views of each cross-matched row plus every catalogue column as
  metadata. Used by evaluation and retrieval, not training.
- Used by `training.train`, `shards_save`, `downstream.*`, `retrieval.*`, contrastive scripts.

**`data/generic.py`**: the dataset for any two instruments ("generic layout": `images_a`,
`images_b`, optional `has_a/has_b`, `neighbor_idx_a/b`, attribute `survey_names`, extra (N,)
columns as labels). No survey-specific preprocessing.
- `GenericNeighborsDataset(h5_path, max_neighbors=5, norm, transform, indices, random_neighbors, seed)`:
  same item contract as `NeighborsDataset`; `neighbor_rows(idx)`, `labels(keys)`.
  `random_neighbors=True` is the random-pairs ablation.
- `GenericPairsDataset` (both views of each anchor, for embedding), `compute_norm_stats`
  (per-instrument mean and std over 2,000 random rows), `survey_names_of`, `save_generic_h5`
  (writes NumPy arrays in this layout).
- `check_generic_h5`: validates a file (shapes, `-1` padding, self-neighbours, NaNs, anchors).
- Used by `training.train` (`data.mode: generic`), `shards_save --mode generic`,
  `downstream.embed`, `umap_latents`. CLI: `python -m galaxy_counter.data.generic --check FILE`
  (exit code 1 on errors).

**`data/neighbor_index.py`**: builds `neighbor_idx_*` arrays with `sky_neighbors(ra_deg, dec_deg, k,`
`radius_deg, candidate_mask)` (haversine BallTree, nearest first, `-1` padding, never itself) or
`group_neighbors(group_id, k)` (random members of the same exposure, night, tile...). Used by
`data.synthetic` and for new data; the real HSC x Legacy index was built by a script not in this repo.

**`data/synthetic.py`**: toy surveys with known physics (size, axis ratio, angle, flux, colour)
and per-field conditions (PSF width, noise). `write_generic_h5` (generic layout, default 32x32,
3 channels, names `survey_a`/`survey_b`; low per-field noise, so the images are signal-dominated;
images stored as `0.1 * arcsinh(x / 0.1)` by default, `asinh_softening=None` for linear fluxes,
the value kept in the file attribute `asinh_softening`)
and `write_hsc_legacy_h5` (a miniature of the real file: same keys, raw units, catalogue column
names). Used by `tests/conftest.py`, notebooks, quickstart.
CLI: `python -m galaxy_counter.data.synthetic [--out PATH] [--layout generic|hsc_legacy] [--n-pairs N] [--seed 0]`
(default `--out outputs/toy/toy_survey.h5`).

**`data/preprocessing.py`**: raw-stamp preprocessing for HSC and Legacy, following AION-1:
`CenterCrop`, `Clamp` (per-band limits `BAND_CENTER_MAX`), `RescaleToLegacySurvey` (divides HSC
by `10**((27 - 22.5)/2.5)`), `RangeCompress` (`arcsinh(x/0.01)*0.01*10`, with `backward`), and
the entry point `preprocess_image_v2(image, crop_size, survey)` (5 HSC or 4 Legacy channels;
band lists `HSC_BANDS`, `LEGACY_BANDS`, the latter named `DES-*`). `preprocess_image` is older.

**`data/transforms.py`**: `center_crop`, `center_mask`, and `zoom_legacy_image(leg_im, factor=0.64)`:
centre-crop 64% of the Legacy stamp and bilinearly resample it back to full size, so Legacy covers
the HSC field of view (0.168 / 0.262 arcsec per pixel is about 0.64).

**`data/normalization.py`**: `NORM_DICT`, the (mean, std) per key applied after preprocessing:
`hsc`, `legacy`, `legacy_zoom` (48x48) and `hsc96`, `legacy96`, `legacy96_zoom` (96x96).

**`data/paired.py`**: datasets for the preprocessed paired 48x48 HDF5 (`hsc_images`,
`legacy_images`): `HSCLegacyDatasetZoom` (both `prepare_embeddings`), `HSCLegacyDataset` (no zoom;
experiments only), `calculate_legacy_stats_before_after_zoom` (measured `legacy_zoom`).

**`data/shards_save.py`** and **`data/shards_merge.py`**: pre-bake training batches, because random
reads from a large HDF5 are slow. `shards_save` iterates once over `NeighborsDataset` (or the
generic dataset) and writes padded batches to `neighbors_shard_NNNN.h5` (`save_shard`,
`build_dataset`). `shards_merge` (`create_vds`) writes `train_neighbors.vds` (all shards but the
last) and `val_neighbors.vds` (the last shard); the VDS stores absolute shard paths. CLIs:
`shards_save --out-dir DIR [--source H5] [--mode neighbors|generic] [--max-neighbors 5]` (also
`--batch-size 64`, `--num-workers 8`, `--chunks-per-file 50`, `--norm auto|none`) and
`shards_merge --in-dir DIR --out-dir DIR`.

## `models/`: the model

**`models/flow_matching.py`**: the method.
- `ResNetEncoder(in_channels, cross_attention_dim, pretrained, zero_init_last=True)`: timm
  ResNet-18 (`features_only`; first conv replaced when `in_channels != 3`). The layer4 map
  (stride 32) is projected by a 1x1 conv to `cross_attention_dim` and flattened to tokens
  `(B, S, D)`: S = 4 for 48x48, S = 1 for 32x32. `intermediate_states` prints feature shapes.
- `ConditionalFlowMatchingModule` (Lightning module): `encoder_1`, `encoder_2`, `velocity_model`
  (diffusers `UNet2DConditionModel`, four `CrossAttnDownBlock2D` and four `CrossAttnUpBlock2D`,
  channels `model_channels * channel_mult`). Methods: `forward`, `compute_loss`, `training_step`,
  `validation_step`, `sample` (Euler integration from Gaussian noise), `compute_mse`,
  `on_validation_epoch_end` (sample grids, `val/mse*`, UMAP), `plot_latent_space`,
  `configure_optimizers`. Constructor defaults: `lr_schedule="cosine"`, `lambda_geometric=0.0`,
  `encoder_zero_init_last=True`, `survey_names=("hsc", "legacy")` (the training CLI has the same
  defaults for the first three; it takes `survey_names` from the dataset).
  `concat_conditioning=True` raises.
- `load_checkpoint(path, map_location="cpu", strict=True, **overrides)`: loads in eval mode,
  including the paper checkpoints trained with the research code (extra hyperparameters are
  dropped when they are at their "off" values, otherwise it raises). `is_h100_gpu`: logging only.
- Used by `training.train`, `downstream.*`, `retrieval.build_latents`, the tests and notebooks.

**`models/double_train_fm_neighbors.py`**: alias that re-exports the names above, so old imports
and `--module double_train_fm_neighbors.py` keep working.

## `training/`

**`training/train.py`**: the config-driven training CLI. `DEFAULTS` (sections `run`, `data`,
`model`, `trainer`, `logger`), `load_config` (DEFAULTS, then YAML, then `--set` overrides;
unknown keys raise `KeyError`), `build_datasets`, `build_model`, `main`.

Helpers: `_run_dir` (one run directory per run, shared by all DDP ranks: a start-time stamp,
made unique with `_1`, `_2`, ... if needed and passed to child processes through
`GALAXY_COUNTER_RUN_STAMP`, or `job<SLURM_JOB_ID>.<step>`
under multi-task `srun`), `_is_global_rank_zero` (only rank 0 writes `config.yaml`) and
`_num_devices` (`devices: -1` or `auto` count the visible GPUs).

CLI: `python -m galaxy_counter.training.train --config CONFIG [--set key=value ...] [--dry-run]`.
`run.resume_from` passes a checkpoint to `trainer.fit(ckpt_path=...)` (weights, optimiser, step,
LR schedule; new run directory). With `data.norm: auto`, `build_datasets` writes the measured
values back into the config before it is saved.

## `downstream/`: embeddings, probes, plots

Generic tools (any data):
- **`embed.py`**: `load_model` (wraps `load_checkpoint`), `encode(model, images, pooling)`
  returns `(physics, instrument)` arrays ("flat" = S*D features, "mean" = D),
  `embed_generic_dataset` (both views of each anchor, keys `physics_<name>`,
  `instrument_<name>`, `rows`).
- **`probe.py`**: `r2_probe(features, target, kind="mlp"|"ridge")` (scikit-learn, 10% held out)
  and `probe_table` (labels x embeddings DataFrame).
- **`umap_latents.py`**: one joint UMAP per latent over both instruments' views, plus the pair
  distance ratio (matched-view distance / random-pair distance). `pair_distance_ratio`, `umap_2d`,
  `latent_umaps`, `plot_latent_umaps`, `embed_hsc_legacy`. Needs `umap-learn`. CLI:
  `umap_latents --checkpoint CKPT [--layout generic|hsc_legacy] [--data H5] [--n 4096]`, plus
  `--color-by COLUMN`, `--out PNG`, `--save-npz`.

HSC x Legacy development pipeline (see the caveat under "How evaluation flows"):
- **`prepare_embeddings.py`**: for one checkpoint, writes
  `downstream_{mmu,legacy_provabgs,neighbors}_<suffix>.h5` with six embeddings (`hsc_encoder1/2`, `legacy_encoder1/2`,
  `hsc_legacy_encoder1/2`) from the checkpoint, from an untrained twin (`_untrained`; the
  checkpoint's hyperparameters, `lambda_geometric=0`, seeded with `--seed`) and as N(0,1) noise
  (`_random`), plus `labels/*`. Also holds the target lists that `train_probes`
  imports (`physics_mmu`, `instrument_neighbors_legacy`, ...). Flags: `--checkpoint`,
  `--suffix`, `--output-dir`, `--batch-size`, `--seed`, `--datasets`, `--module`.
- **`train_probes.py`**: five tasks (`TASKS`); a Lightning MLP (256, 128) per task on a 90/10
  split, on the physics latent (`hsc_legacy_encoder1`), the instrument latent
  (`hsc_legacy_encoder2`), the untrained twin and the random embeddings, plus a training-mean
  baseline. Writes `predict_all_<suffix>.csv` (`r2_`/`mae_` for `physics`, `instrument`,
  `untrained`, `random`, `mean`). Flags: `--suffix`, `--output-dir`, `--seed`, `--no-gpu`.
- **`plot_r2.py`**: bar chart from that CSV (`predict_all_<suffix>_plot_v2.png`).
- **`prepare_pixel_baseline.py`** and **`train_probes_pixel_baseline.py`**: per-band mean and std
  of the raw stamps (16 numbers) as a no-model baseline for the instrument probes
  (`downstream_neighbors_baseline.h5`, then `predict_baseline.csv`).

## `retrieval/`: nearest neighbours in latent space

- **`build_latents.py`**: physics and instrument embeddings of both views for the first
  `--max-examples` (default 200,000) cross-matched rows (`NeighborsSimpleDataset`), saved to
  `<output_dir>/retrieval/neighbor_latents_<suffix>.h5`.
- **`search.py`**: for a query index, the top `K_NEIGHBORS` (30) in each latent, searched over HSC
  and Legacy together; plots `query_<i>.png`. `--batch-start/--batch-end` loop over queries and
  append to `neighbors_summary.csv`.
- **`plot_query.py`**: compact grid for one query from `neighbors_summary.csv`
  (`--query-idx`, `--summary-csv`, `--neighbors-h5`, `--out`).

## `baselines/contrastive/`: the contrastive baseline

A dual encoder trained only with contrastive losses, on the same pre-baked batches. Described in
[architecture.md](architecture.md#the-contrastive-baseline).
- **`model.py`**: `ResNetEncoder` (global average pool, one vector per image), `ProjectionHead`,
  `DualEncoderContrastiveModule` (`encoder_galaxy`: symmetric in-batch InfoNCE between target and
  `samegal`; `encoder_instrument`: multi-positive InfoNCE, positives = the valid neighbours).
- **`train.py`**: constants at the top, no flags; reads `precomputed_h5`, writes under
  `<checkpoint_dir>/contrastive_baseline/`, logs to W&B.
- **`prepare_embeddings.py`**, **`train_probes.py`**, **`plot_r2.py`**: downstream pipeline with a
  fourth dataset `hsc_provabgs`, under `<output_dir>/contrastive_downstream/`. **`build_latents.py`**,
  **`search.py`**: retrieval, under `<output_dir>/contrastive_retrieval/`.
- **`check_batch.py`**: pytest-style checks outside `tests/` (run `pytest` on the file); two of
  the three need `precomputed_h5`.

## configs/, scripts/, data/metadata/, experiments/

| File | Purpose |
|---|---|
| `configs/train_paper.yaml` | paper model: 48x48, 4 channels, `model_channels` 128, `channel_mult` [1, 2, 4, 4], `cross_attention_dim` 16, `lambda_geometric` 0, batch 64, 1.5M steps split over 4 GPUs, bf16-mixed, `data.mode: precomputed`, W&B. Sets `lr_schedule: cosine`; the published runs used `paper` |
| `configs/train_toy.yaml` | toy survey: 32x32, 3 channels, `model_channels` 32, lr 1e-4 with `lr_schedule: cosine`, `encoder_zero_init_last: false`, 300 steps (a smoke test), 1 device, 32-bit, CSV logger, `num_umap_batches: 0` |
| `configs/paths.example.yaml` | every paths key with placeholders; copy to `configs/paths.yaml` |
| `scripts/run_neighbors_train.sh` | `training.train --config ${CONFIG:-configs/train_paper.yaml} "$@"` |
| `scripts/slurm_train.sbatch` | one node, 4 GPUs, `srun` the training CLI; sets `TORCH_BLAS_PREFER_HIPBLASLT=0` for AMD |
| `scripts/run_downstream_prepare.sh`, `run_downstream_predict.sh` | `downstream.prepare_embeddings`, `downstream.train_probes` |
| `scripts/run_neighbor_search.sh` | `retrieval.build_latents` (despite the name) |
| `scripts/run_baseline_train.sh` | `baselines.contrastive.train` |
| `data/metadata/leagcy_{train,eval}_overlap_df.csv` | PROVABGS x Legacy rows: `TARGETID`, `file_idx`, `parquet_file`, `row_in_file`, `abs_index`. `abs_index` is matched against the paired file's `indices` dataset. The `leagcy` spelling is the real file name |
| `data/metadata/hsc_train_overlap_df.csv` | the same for PROVABGS x HSC; only the contrastive `prepare_embeddings` reads it |
| `experiments/legacy_datasets.py` | triplet, lens and mask datasets of the earlier single-neighbour model |
| `experiments/aion_benchmark/` | comparison with AION-1 embeddings (needs the `aion` package) |
| `experiments/visualization/` | research-era plotting scripts (UMAPs, reconstructions, lenses) |

The experiment scripts use old flat imports (`from neighbors import ...`,
`from double_train_fm_neighbors import ...`) and hard-coded data locations: they need edits to run.

## How a training step flows through the code

1. `training/train.py::main` parses `--config`, `--set` and `--dry-run`. `load_config` merges
   `DEFAULTS`, the YAML and the overrides; `main` prints the result and stops if `--dry-run`.
2. `pl.seed_everything(run.seed)`, then `build_datasets(data_cfg, seed)` picks the dataset by
   `data.mode`:

   | `data.mode` | Dataset | Collate | Survey names |
   |---|---|---|---|
   | `precomputed` | `NeighborsPrecomputedDataset` | `simple_collate` | the two values in `meta_survey`, in order of appearance (else `hsc`, `legacy`) |
   | `neighbors` / `neighbors_ram` | `NeighborsDataset` / `NeighborsDatasetRawRAM` | `collate_neighbors` | `("hsc", "legacy")` |
   | `generic` | `GenericNeighborsDataset` (+ `compute_norm_stats` when `norm: auto`) | `collate_neighbors` | file attribute |

   `random_split` takes `val_ratio` of the anchors for validation.
3. `DataLoader(shuffle=True, drop_last=True)`. Each batch is
   `(targets, samegals, sameins, masks, metadata)` with shapes (B, C, H, W), (B, C, H, W),
   (B, K, C, H, W) and (B, K) bool.
4. `_run_dir` picks the run directory `<checkpoint_dir>/<run.name>/<stamp>/` (shared by all
   DDP ranks), and rank 0 writes `config.yaml` into it; `build_model` checks the `model` keys
   against the constructor and builds `ConditionalFlowMatchingModule`. Then a logger (`wandb`,
   `csv` or `none`), two `ModelCheckpoint` callbacks (best `val/loss`, latest) and a
   `pl.Trainer` with `max_steps` = `num_steps` (divided by the device count from `_num_devices`
   if `scale_steps_by_devices`), DDP when there is more than one device. Then
   `trainer.fit(..., ckpt_path=run.resume_from)`.
5. `training_step(batch)` calls `compute_loss(batch)`: `x_1` = targets, `x_0 ~ N(0, I)`,
   `t ~ U(0, 1)` per example, `x_t = (1 - t) x_0 + t x_1`, target velocity `x_1 - x_0`, MSE per
   example (central 48x48 only if `mask_center`), averaged. If `lambda_geometric > 0` it adds a
   Sinkhorn loss (geomloss) between `encoder_1(target)` and `encoder_1(samegal)`. Logs `train/loss`,
   `train/loss_generative_total`, `train/loss_generative_<survey>`, `train/loss_geom_total`.
6. `forward(x_t, t, samegal, sameins, masks)`: `encoder_1(samegal)` gives `(B, S, D)`;
   `encoder_2` runs on `sameins` flattened to `(B*K, C, H, W)`, is reshaped to `(B, K, S, D)`,
   multiplied by the mask and flattened to `(B, K*S, D)`; the two are concatenated to
   `(B, (1+K)*S, D)` and passed as `encoder_hidden_states` to the UNet with timestep `t * 1000`.
   With the paper config S = 4, D = 16, K <= 5: at most 24 tokens.
7. `configure_optimizers`: AdamW plus the `lr_schedule` (see
   [training.md](training.md#learning-rate-schedule) for the `paper` quirk).
8. Every `val_check_interval` steps, `validation_step` logs the same losses under `val/` and
   caches the first batch; `on_validation_epoch_end` samples it (`sample`, Euler,
   `num_integration_steps`) for sample grids and `val/mse`, `val/mse_32`, `val/mse_<survey>`, and
   draws a UMAP grid if `num_umap_batches > 0`.

## How evaluation flows

1. **Any data.** `embed.load_model` -> `embed_generic_dataset` (`GenericPairsDataset` -> `encode`
   -> `encoder_1` / `encoder_2` -> pooling) -> `probe.probe_table` with `dataset.labels()`;
   `umap_latents` for maps. Compare with an untrained model of the same hyperparameters.
2. **HSC x Legacy development pipeline.** `prepare_embeddings` -> `train_probes` -> `plot_r2`
   (pixel baseline: `prepare_pixel_baseline` -> `train_probes_pixel_baseline`). This is the
   earlier development pipeline: the MMU subset (first 8,192 rows of the paired 48x48 file),
   PROVABGS x Legacy, and 4,096 cross-matched rows of the neighbours file. The paper's final
   downstream table came from a later, unified evaluation on a single set of 5,469 cross-matched
   galaxies, run with the research code, which is not in this repository. This pipeline does not
   reproduce the paper table.
3. **Retrieval.** `retrieval.build_latents` -> `retrieval.search` -> `retrieval.plot_query`.
4. **Counterfactuals.** `model.sample(samegal, sameins, masks, num_steps)` with neighbours from
   other conditions re-observes an object under those conditions.
5. **Contrastive baseline.** `baselines.contrastive.train` -> `prepare_embeddings` ->
   `train_probes` -> `plot_r2`, and `build_latents` -> `search`.

## HSC x Legacy-specific versus generic code

Generic (works for any two instruments): `models/flow_matching.py` (the maths),
`training/train.py` with `data.mode: generic`, `data/generic.py`, `data/neighbor_index.py`,
`data/synthetic.write_generic_h5`, `data/shards_save --mode generic`, `downstream/embed.py`,
`downstream/probe.py`, `umap_latents --layout generic`, `paths.py`, `viz.py`.

| HSC x Legacy assumption | Where it lives |
|---|---|
| File keys `images_hsc`, `images_legacy`, `neighbor_idx_hsc/legacy`, `source_type == 0` anchors | `data/neighbors.py`, `umap_latents.embed_hsc_legacy`, `prepare_pixel_baseline`, `retrieval/plot_query.py` |
| Band lists, 5 HSC / 4 Legacy channels, clamp limits, zeropoints 27 and 22.5 | `data/preprocessing.py` |
| Drop HSC y (`[:4]`) | `data/neighbors.py`, `umap_latents.embed_hsc_legacy`, `prepare_pixel_baseline` |
| Legacy zoom 0.64 (pixel-scale ratio) | `data/transforms.zoom_legacy_image`, called from `data/neighbors.py`, `data/paired.py`, `prepare_embeddings` |
| `NORM_DICT` constants | `data/normalization.py` |
| Paired-file keys `hsc_images`, `legacy_images` (and `indices` for the row maps) | `data/paired.py`, both `prepare_embeddings` |
| Label columns, task lists, HSC pixel scale 0.168 for PSF FWHM | `prepare_embeddings.py`, `train_probes.py`, `train_probes_pixel_baseline.py`, `plot_r2.py` |
| Fallback untrained-model architecture (48x48, 4 channels, paper sizes) when no hyperparameters are passed | `prepare_embeddings._load_untrained_model` |
| Row-map CSVs | `data/metadata/`, read through `metadata_dir` |
| Default `survey_names=("hsc", "legacy")`; variables named `hsc`/`legacy` mean `survey_names[0]`/`[1]`; central crops 48 and 32 in `val/mse*` | `models/flow_matching.py` (logging and plots only) |

## Tests

`pytest` (dev extra) runs the CPU test suite in `tests/` (a few minutes on 4 cores);
`conftest.py` builds toy files once per session (`generic_h5`, `hsc_h5`) and provides
`tiny_model_kwargs` (a small model configuration). `test_lr_schedules` runs for four
schedules; the UMAP test is skipped without `umap-learn`.

| File | Covers |
|---|---|
| `test_data.py` | `NeighborsDataset` contract (anchor count, parity, shapes, masks vs `num_same_instrument`); `NeighborsSimpleDataset` metadata; `GenericNeighborsDataset` (names, neighbours exclude self and need the view, random neighbours, labels); `sky_neighbors` and `group_neighbors`; `check_generic_h5` flags a self-neighbour; a `save_generic_h5` file passes the checker and loads |
| `test_paths.py` | env var beats YAML; old key alias; unset keys explain themselves; unknown key raises |
| `test_preprocessing.py` | `preprocess_image_v2` shapes; `RangeCompress` round trip; zoom keeps shape |
| `test_shards.py` | `shards_save` -> `shards_merge` -> `NeighborsPrecomputedDataset` |
| `test_model.py` | shapes, loss and sampling; padded neighbour content has no effect; unknown `lr_schedule` rejected; LR per step for `paper`, `cosine`, `linear`, `constant`; `load_checkpoint` accepts research-code hyperparameters and refuses other variants |
| `test_downstream.py` | `r2_probe` and `probe_table`; `encode` and `embed_generic_dataset` shapes; UMAP figure and pair distance ratio; `train_probes` reads the `_untrained` and `_random` embeddings for their own variants; the `prepare_embeddings` untrained twin is seeded, has the checkpoint's architecture and sets `lambda_geometric=0` |
| `test_training_cli.py` | config layering and typo errors; both shipped configs resolve; 2-step toy run writes `config.yaml` (with the measured `data.norm`) and `latest-step=2.ckpt`, then `run.resume_from` continues it to step 3 in a new run directory |

## Conventions

- **Survey names.** The HSC x Legacy code uses lowercase `"hsc"` and `"legacy"` (also the
  `NORM_DICT` and `preprocess_image_v2` keys). Generic files store theirs in the
  `survey_names` attribute (default `a`, `b`; the toy uses `survey_a`, `survey_b`), and generic
  dataset keys use the suffixes `_a`/`_b`. `metadata["anchor_survey"]` carries the target's name;
  the model uses it for metric names and plot labels only, never in the loss.
- **Masks.** `masks[i, j]` is True for a real neighbour, False for padding (zero images whose
  tokens the model multiplies by 0). `-1` marks an empty slot in `neighbor_idx_*`.
- **Anchor parity.** Anchor position `idx` (in the dataset, before `random_split`) uses the first
  instrument (HSC, or A) as the target when `idx` is even and the second when it is odd.
  `shards_save` reads in order (`shuffle=False`), so shards keep the alternation.
- **Encoders.** `encoder_1` = physics = `samegal`; `encoder_2` = instrument = `sameins`. Time `t`
  is in [0, 1] (`t = 1` is data) and reaches the UNet as `t * 1000`.
- **Outputs.** Under `./outputs/` (relative to the working directory): `checkpoints`,
  `downstream`, `retrieval`, `umap`, `toy`, `contrastive_*`. `outputs/`, `figures/`, `*.h5`,
  `*.ckpt`, `*.png` and `configs/paths.yaml` are git-ignored.
- **Paths and configs.** Never hard-code a data path: add a key to `paths.KEYS` and read it with
  `paths.require` (or `paths.get` at module level); explicit flags still win. Unknown config keys
  are errors, so a new model argument must also be added to `DEFAULTS["model"]`.

## Known quirks

- `retrieval.search` batch mode writes `neighbors_summary.csv` into `--out` (default
  `<output_dir>/retrieval`), but `plot_query` looks in `<output_dir>/retrieval/query_results/`
  by default; pass `--out <output_dir>/retrieval/query_results` to `search` or `--summary-csv`
  to `plot_query`.
- Resuming restores the LR schedule of the original run, including its length: raise
  `trainer.num_steps` on resume and the cosine is not stretched (the LR rises again after the
  original end).
- The contrastive baseline uses `CosineAnnealingLR(T_max=trainer.max_epochs)` with step-based
  training: the same alternating learning rate as `lr_schedule: paper`.
- Some messages and docstrings still use old script names (`prepare_all`, `predict_all`,
  `make_latents_all.py`, `baseline_all.py`, `neighbors_plot.py`).

## Package history: old to new module paths

The repository was extracted from the research code in March 2026 and reorganised in
December 2026. Paths are relative to `src/galaxy_counter/`.

| Old | New |
|---|---|
| `neighbors.py` | `data/neighbors.py` |
| `data.py` | `data/paired.py` + `data/transforms.py` + `data/normalization.py` (triplet, lens and mask datasets: `experiments/legacy_datasets.py`) |
| `preprocessing/image_preprocessing.py` | `data/preprocessing.py` |
| `models/double_train_fm_neighbors.py` | `models/flow_matching.py` (old name kept as an alias module) |
| `train/neighbours_train.py` | `training/train.py` |
| `downstream/prepare_all.py` | `downstream/prepare_embeddings.py` |
| `downstream/predict_all.py` | `downstream/train_probes.py` |
| `downstream/predict_baseline.py` | `downstream/train_probes_pixel_baseline.py` |
| `downstream/makeplot_v2.py` | `downstream/plot_r2.py` |
| `neighbor_search/make_latents_all.py` | `retrieval/build_latents.py` |
| `neighbor_search/search_neighbors.py` | `retrieval/search.py` |
| `neighbor_search/neighbors_plot.py` | `retrieval/plot_query.py` |
| `baseline/*` | `baselines/contrastive/*` (`dual_encoder_contrastive.py` -> `model.py`, `train_dual_encoder_contrastive.py` -> `train.py`, `test_dual_encoder_contrastive.py` -> `check_batch.py`, `contrastive_neighbors/make_latents_all.py` -> `build_latents.py`, `contrastive_neighbors/search_neighbors.py` -> `search.py`, `downstream/{prepare_all,predict_all,makeplot_v2}_contrastive.py` -> `{prepare_embeddings,train_probes,plot_r2}.py`) |
| `scripts/save_neighbor_shards.py`, `scripts/merge_neighbor_shards.py` | `data/shards_save.py`, `data/shards_merge.py` (now CLIs) |

New: `paths.py`, `viz.py`, `data/generic.py`, `data/neighbor_index.py`, `data/synthetic.py`,
`downstream/{embed,probe,prepare_pixel_baseline,umap_latents}.py`, `configs/train_paper.yaml`,
`configs/train_toy.yaml`, `scripts/slurm_train.sbatch` and `tests/`.
