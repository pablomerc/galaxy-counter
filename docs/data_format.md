# Data formats

This page lists every file the package reads or writes: dataset names, shapes, dtypes,
attributes, and the class or command on each side. `N` is the number of rows, `C` channels,
`H x W` pixels and `K` neighbour slots. Module paths are relative to `galaxy_counter`.

The HSC x Legacy neighbours file (about 600 GB) and the paper checkpoints are not distributed
with this repository. They are available from the authors on request. To work without them,
use the toy survey (section 3) or your own data ([adapting_to_new_data.md](adapting_to_new_data.md)).

## Overview

| # | File | Written by | Read by |
|---|------|------------|---------|
| 1 | HSC x Legacy neighbours HDF5 | outside this repo (toy: `data.synthetic --layout hsc_legacy`) | `NeighborsDataset`, `NeighborsDatasetRawRAM`, `NeighborsSimpleDataset`, `data.shards_save` |
| 2 | Shards `neighbors_shard_XXXX.h5`, `train_neighbors.vds`, `val_neighbors.vds` | `data.shards_save`, `data.shards_merge` | `NeighborsPrecomputedDataset` (`data.mode: precomputed`) |
| 3 | Generic two-instrument HDF5 | you, or `data.synthetic` | `GenericNeighborsDataset`, `GenericPairsDataset`, `data.generic --check` |
| 4 | Paired 48x48 HDF5, MMU metadata HDF5, PROVABGS FITS | outside this repo | `HSCLegacyDataset(Zoom)`, `downstream.prepare_embeddings` |
| 5 | `downstream_*.h5`, probe CSVs | `downstream.prepare_embeddings`, `prepare_pixel_baseline`, `train_probes*` | `downstream.train_probes*`, `downstream.plot_r2` |
| 6 | `neighbor_latents_<suffix>.h5` | `retrieval.build_latents` | `retrieval.search` |
| 7 | `data/metadata/*_overlap_df.csv` | shipped in the repo | `downstream.prepare_embeddings`, contrastive baseline |
| 8 | Batch tuple (in memory) | dataset classes + collate functions | `ConditionalFlowMatchingModule` |
| 9 | Training run directory | `training.train` | you, `load_checkpoint` |

**Where files are looked up.** `galaxy_counter.paths` resolves input paths. The environment
variable `GALAXY_COUNTER_<KEY>` wins over `configs/paths.yaml` (a git-ignored copy of
`configs/paths.example.yaml`), which wins over the default. `python -m galaxy_counter.paths`
prints what is in effect.

| Key | Format | Key | Format |
|-----|--------|-----|--------|
| `neighbors_h5` | 1 (or 3 in `data.mode: generic` when `data.path` is null) | `metadata_dir` | 7 (default `data/metadata`) |
| `precomputed_h5` | 2 (a shard or the train VDS) | `checkpoint_dir` | 9 (default `./outputs/checkpoints`) |
| `mmu_images_h5`, `mmu_metadata_h5` | 4 | `output_dir` | 5, 6 (default `./outputs`) |
| `provabgs_train_fits`, `provabgs_eval_fits`, `hsc_provabgs_train_fits` | 4 | | |

## 1. HSC x Legacy neighbours HDF5

One row per object from the Hyper Suprime-Cam (HSC) and Legacy Survey catalogues. The
cross-matched pairs come from the public HuggingFace dataset
`Smith42/legacysurvey_hsc_crossmatched`. The neighbour index was computed separately; its
script is not part of this repo.

| `source_type` | Meaning | Rows |
|---------------|---------|------|
| 0 | cross-matched: image in both surveys | 103,741 |
| 1 | HSC only | 262,965 |
| 2 | Legacy only | 101,491 |
| | total | 468,197 |

| Dataset | Shape | Dtype | Content |
|---------|-------|-------|---------|
| `images_hsc` | (N, 5, 160, 160) | float32 | HSC g, r, i, z, y; 0.168 arcsec/pixel; flux zeropoint 27 |
| `images_legacy` | (N, 4, 160, 160) | float32 | Legacy g, r, i, z; 0.262 arcsec/pixel; nanomaggies (zeropoint 22.5) |
| `source_type` | (N,) | integer | see above |
| `neighbor_idx_hsc` | (N, 100) | int64 | rows with an HSC image near this object on the sky; -1 = empty slot |
| `neighbor_idx_legacy` | (N, 100) | int64 | same for rows with a Legacy image |
| `neighbor_dist_hsc`, `neighbor_dist_legacy` | (N, 100) | float | distances to those neighbours (not read by the code) |
| `ra`, `dec`, `healpix`, `object_id_hsc`, `object_id_legacy` | (N,) | | position and identifiers |
| catalogue columns | (N,) | | e.g. `legacy_PSFSIZE_G`, `legacy_PSFDEPTH_*`, `legacy_GALDEPTH_*`, `legacy_NOBS_*`, `legacy_EBV`, `legacy_SHAPE_R`, `legacy_SHAPE_E1`, `legacy_SERSIC`, `legacy_TYPE`, `hsc_*_cmodel_flux`, `hsc_*_sdssshape_psf_shape11/12/22`, `hsc_i/r/z_variance_value`, `legacy_image_ivar`, `legacy_image_psf_fwhm` |

Attributes: `matching_radius_arcsec = 1.0`, `neighbor_radius_deg = 0.05`, `max_neighbors = 100`.
Neighbours are the sky k-nearest neighbours within 0.05 deg, drawn from rows that have an image
from that survey. Objects close on the sky share PSF, depth and sky background, so they stand in
for "same observing conditions". Training reads only `source_type`, `images_*` and
`neighbor_idx_*`. The other columns become labels downstream.

### What the readers do (`data/neighbors.py`)

1. **Anchors** are rows with `source_type == 0` and at least one valid entry in both
   `neighbor_idx_hsc` and `neighbor_idx_legacy`.
2. **Parity rule.** Anchor number `idx` (its position in the anchor list, not its HDF5 row) uses
   HSC as the target when `idx % 2 == 0` and Legacy when it is odd. An anchor is always seen in
   the same direction; half the anchors target each survey.
3. **Neighbours** come from the target survey's list: the first `max_neighbors` entries that
   are not -1.
4. **Preprocessing** (`preprocess_raw_image`) is applied to the target, the same-galaxy view and
   each neighbour:

| Step | Operation | Code |
|------|-----------|------|
| 1 | centre crop 160 -> `crop_size` (48) | `data.preprocessing.CenterCrop` |
| 2 | clamp each band to +-`BAND_CENTER_MAX`: HSC g,r,i,z,y = 80, 110, 200, 330, 500; Legacy g,r,i,z = 6, 15, 20, 25 (keys `DES-G`..`DES-Z`) | `Clamp` |
| 3 | HSC only: divide by 10**((27 - 22.5)/2.5) (about 63.1) to reach the Legacy flux scale | `RescaleToLegacySurvey` |
| 4 | range compression `arcsinh(x / 0.01) * 0.01 * 10` | `RangeCompress` |
| 5 | Legacy only: crop the central round(0.64 x 48) = 31 px and resize back to 48 px (bilinear, antialiased), so both surveys cover about 8 arcsec | `data.transforms.zoom_legacy_image` |
| 6 | `(x - mean) / std` with `NORM_DICT["hsc"]` or `NORM_DICT["legacy_zoom"]` | `data.normalization` |
| 7 | HSC only: keep channels 0-3 (drop y) | `__getitem__` |

Steps 1-4 are `data.preprocessing.preprocess_image_v2`. `NORM_DICT` holds one scalar
(mean, std) pair per key: `hsc` (0.022, 0.05), `legacy` (0.023, 0.063), `legacy_zoom`
(0.045, 0.078), and for 96x96 crops `hsc96` (0.00897, 0.0312), `legacy96` (0.0108, 0.050),
`legacy96_zoom` (0.0173, 0.053).

| Class | Returns per item | Notes |
|-------|------------------|-------|
| `NeighborsDataset(hdf5_path, norm_dict, crop_size=48, max_neighbors=15)` | `(target, samegal, sameins, metadata)` | lazy HDF5 reads, one handle per worker; neighbours read in increasing row order |
| `NeighborsDatasetRawRAM(...)` | same | loads `images_hsc` and `images_legacy` into RAM first: about 240 GB + 192 GB for the full file |
| `NeighborsSimpleDataset(hdf5_path, norm_dict, crop_size=48)` | `(hsc (4,48,48), legacy (4,48,48), metadata)` | all `source_type == 0` rows (no neighbour filter); `metadata` has `idx`, `index_mmu` (the HDF5 row) and every other dataset at that row except `source_type`, `images_*`, `neighbor_idx_*`, `neighbor_dist_*` |

The training config and `shards_save` set `max_neighbors` to 5. The code calls the
cross-matched rows "MMU" rows (`indexes_mmu`, `index_mmu`).
`python -m galaxy_counter.data.synthetic --layout hsc_legacy --out FILE` writes a toy miniature
with the keys the readers and probes use, in the same dtypes and units (32 pairs + 32 HSC-only +
32 Legacy-only rows, 64x64 stamps, 20 neighbour slots).

## 2. Pre-baked shards and the train/val VDS

Random reads of neighbour images from a large HDF5 are slow. `shards_save` runs the dataset
once and writes finished batches to compressed shards. Training then loads them into RAM.

```bash
python -m galaxy_counter.data.shards_save --out-dir SHARD_DIR --max-neighbors 5   # --source defaults to paths 'neighbors_h5'
python -m galaxy_counter.data.shards_merge --in-dir SHARD_DIR --out-dir OUT_DIR
```

Other `shards_save` flags: `--mode neighbors|generic` (default `neighbors`), `--batch-size 64`,
`--num-workers 8`, `--chunks-per-file 50` (batches per shard, so 3,200 rows per shard by
default), `--norm auto|none` (generic mode only). It does not shuffle, so the parity pattern is
kept. Each `neighbors_shard_XXXX.h5` holds:

| Dataset | Shape | Dtype | Notes |
|---------|-------|-------|-------|
| `targets` | (n, C, H, W) | float32 | preprocessed and normalised; lzf compression |
| `samegals` | (n, C, H, W) | float32 | same object, other survey; lzf |
| `sameins` | (n, K, C, H, W) | float32 | zero-padded to `K = --max-neighbors`; lzf |
| `neighbor_masks` | (n, K) | bool | True = real neighbour |
| `meta_idx` | (n,) | int64 | anchor position in the source dataset |
| `meta_num_same_instrument` | (n,) | int32 | number of real neighbours |
| `meta_survey` | (n,) | bytes | anchor survey name (`hsc`/`legacy`, or the generic `survey_names`) |

If the run crashes, the buffered batches go to `neighbors_shard_XXXX_recovery.h5`, which
`shards_merge` skips. `shards_merge` needs at least 2 shards. It writes two HDF5 virtual
datasets (VDS: thin index files that read through to the shards; no data is copied):
`train_neighbors.vds` (all shards but the last) and `val_neighbors.vds` (the last shard), with
the shard dataset names. Shard paths are stored as absolute paths, so do not move the shards.

`NeighborsPrecomputedDataset(hdf5_path)` reads every dataset fully into RAM. At 48x48x4 with
K = 5 a sample is about 258 kB, so the 103,741 cross-matched rows need under 27 GB. Missing
`meta_*` datasets fall back to zeros and `"unknown"`. `training.train` takes the survey names
from `meta_survey` in order of first appearance (the even-anchor survey first), or
`("hsc", "legacy")` if there are not exactly two. Point `precomputed_h5` at the train VDS.
Training makes its own validation split from it (`data.val_ratio`), so `val_neighbors.vds` is
only for separate evaluations.

## 3. Generic two-instrument layout

Use this layout for your own data. It is specified in the docstring of
[`data/generic.py`](../src/galaxy_counter/data/generic.py). One row per object:

| Dataset / attribute | Shape | Dtype | Required | Content |
|---------------------|-------|-------|----------|---------|
| `images_a` | (N, C, H, W) | float32 | yes | view from instrument A |
| `images_b` | (N, C, H, W) | float32 | yes | view from instrument B (zeros where missing) |
| `has_a`, `has_b` | (N,) | bool | no (default all True) | which views exist |
| `neighbor_idx_a` | (N, K) | integer | yes | rows seen by A under similar conditions; -1 = empty |
| `neighbor_idx_b` | (N, K) | integer | yes | same for B |
| `attrs["survey_names"]` | 2 strings | | no (default `["a", "b"]`) | instrument names |
| any other (N,) dataset | (N,) | int, uint, float or bool | no | catalogue columns, used as probe labels |

Rules:

- `images_a` and `images_b` have the same shape: same channel count and size. Select or pad
  bands and resample before writing. Images must be square; the checker warns below 32 px.
- Images are stored already preprocessed (cropped, range-compressed). The dataset only applies
  an optional `transform(image, survey_name)` and normalisation. Range compression matters for
  stable training: astronomical images span orders of magnitude, so with linear fluxes a few
  bright cores sit tens of standard deviations above the background after `(x - mean) / std`
  and dominate the loss. An arcsinh stretch `s * arcsinh(x / s)` keeps faint structure and noise
  linear (below the softening `s`) and compresses bright pixels logarithmically. The HSC x
  Legacy pipeline uses `RangeCompress` (section 1, step 4); the toy writer uses `s = 0.1`.
- `neighbor_idx_a[i]` points only to rows whose A view exists (`has_a` True), never to `i`
  itself, with values in [-1, N-1]. The same holds for B.
- `survey_names` are two different names.

`GenericNeighborsDataset(h5_path, max_neighbors=5, norm=None, transform=None, indices=None, random_neighbors=False, seed=0)`:

- **Anchors** are rows with `has_a & has_b` and at least one valid neighbour on each side.
  Anchor position `idx` targets A when even and B when odd. Neighbours come from that
  instrument's list (first `max_neighbors` valid entries).
- **Normalisation.** `norm` is `{survey_name: (mean, std)}`, or `None` to keep images as stored.
  `compute_norm_stats(h5_path)` measures one scalar pair per instrument on up to 2,000 random
  rows (seed 0). The training config `data.norm: auto` (the default) calls it.
- **Labels.** `label_keys` are all (N,) numeric or bool datasets except `has_a`/`has_b`.
  `labels(keys)` returns them for the anchors, in dataset order.
- **`random_neighbors=True`** replaces stored neighbours with random rows of the same instrument
  (the "random pairs" ablation).
- `GenericPairsDataset(base)` returns `(view_a, view_b, {"idx", "row"})` to encode both views.

`data.neighbor_index` builds neighbour indices. `sky_neighbors(ra_deg, dec_deg, k, radius_deg,
candidate_mask)` returns `(idx, dist_deg)`, both (N, k): int64 with -1 padding and float32
degrees with NaN padding; a row is never its own neighbour. `group_neighbors(group_id, k,
candidate_mask, seed)` picks random members of the same group (exposure, night, tile).

Check a file with `python -m galaxy_counter.data.generic --check FILE`. It prints `error`,
`warning` and `info` lines and exits with status 1 on any error. Excerpt for the toy survey:

```text
[info   ] 2000 rows, 3 channels, 32x32 pixels -> model in_channels=cond_channels=3, image_size=32
[info   ] neighbor_idx_a: K=10 slots, median 10 valid neighbours per row
[info   ] 1000 training anchors (both views + neighbours on both sides)
OK
```

**Toy survey.** `python -m galaxy_counter.data.synthetic --out outputs/toy/toy_survey.h5` writes
this layout: 1,000 pairs, 500 A-only and 500 B-only rows, 3 channels, 32x32, K = 10,
`survey_names = ["survey_a", "survey_b"]`. It also writes `ra`, `dec`, `field`, the true physics
(`true_size`, `true_axis_ratio`, `true_theta`, `true_log_flux`, `true_colour`) and per-object
conditions (`psf_a`, `psf_b`, `noise_a`, `noise_b`). The per-field noise is kept low on
purpose (`noise_a` 0.005-0.03, `noise_b` 0.01-0.06 in rendered-flux units), so the images are
signal-dominated: when pixel noise dominates the target, the flow-matching loss gives little
reward for using the physics encoder. The images are stored range-compressed,
`0.1 * arcsinh(x / 0.1)` of the rendered fluxes, and the softening is recorded in the file
attribute `asinh_softening` (0.1). From Python, `write_generic_h5(path, asinh_softening=s)`
sets another softening, and `asinh_softening=None` stores linear fluxes (attribute -1.0); the
command line always uses 0.1.

## 4. Paired 48x48 HDF5 and evaluation catalogues

These are inputs of the downstream pipeline only (`data/paired.py`, `downstream.prepare_embeddings`).

**Paired images** (paths key `mmu_images_h5`):

| Dataset / attribute | Shape | Dtype | Content |
|---------------------|-------|-------|---------|
| `attrs["num_images"]`, `["crop_size"]`, `["num_channels"]` | scalars | int | N, 48, 4 |
| `hsc_images` | (N, 4, 48, 48) | float32 | HSC g, r, i, z after steps 1-4 of section 1; not normalised |
| `legacy_images` | (N, 4, 48, 48) | float32 | Legacy after steps 1-4; not zoomed, not normalised |
| `indices` | (N,) | integer | `abs_index` of each row (section 7); needed by `legacy_provabgs` |

`HSCLegacyDataset(hdf5_path, norm_dict, idx_list)` loads the rows into RAM, normalises with
`hsc` / `legacy` and returns `(hsc, legacy)`. `HSCLegacyDatasetZoom(..., is96=False)` also
zooms Legacy and uses `legacy_zoom` (or `hsc96` / `legacy96_zoom`).
`prepare_embeddings.LegacyProvabgsDataset` reads chosen rows and processes them like
`HSCLegacyDatasetZoom`.

**MMU metadata** (paths key `mmu_metadata_h5`): one (M,) dataset per catalogue column, read as
float32. `prepare_embeddings` asks for the names in `METADATA_PARAMS_MMU` (e.g. `EBV`,
`FLUX_G`, `SHAPE_E1`, `SHAPE_R`, `a_g`..`a_z`, `i_cmodel_mag`, `g_sdssshape_psf_shape11`) and
skips missing ones. An optional `indices` dataset gives, for each metadata row, the image row it
describes; without it, metadata row i belongs to image row i. Only image rows 0-8,191 are used.

**PROVABGS catalogues** (`provabgs_train_fits`, `provabgs_eval_fits`): FITS binary tables
(HDU 1) of galaxy properties such as `desi_Z`, `LOG_MSTAR`, `TAGE_MW`, `LOG_Z_MW` and `sSFR`.
All one-dimensional columns are kept except `rgb`, `tok_image`, `tok_image_hsc`,
`tok_spectrum_desi`, `PROVABGS_MCMC`, `PROVABGS_THETA_BF` and `PROVABGS_LOGMSTAR`; `IS_*` int8
columns become bool. Rows are joined on `legacy_object_id`. The contrastive baseline also reads
`hsc_provabgs_train_fits`, joined on `hsc_object_id`.

## 5. Downstream outputs

This is the development evaluation pipeline (`prepare_embeddings` -> `train_probes` ->
`plot_r2`). It uses the MMU 8,192-galaxy subset, PROVABGS x Legacy, and a 4,096-row subset of
the neighbours file. The paper's final downstream table came from a later, unified evaluation on
a single 5,469-galaxy cross-matched set. That evaluation lives in the research code, not in this
repo, so these files do not reproduce the paper table. Commands: [evaluation.md](evaluation.md).

`python -m galaxy_counter.downstream.prepare_embeddings --checkpoint CKPT --suffix S` writes into
`--output-dir` (default `<output_dir>/downstream`):

| File | Rows | Labels |
|------|------|--------|
| `downstream_mmu_S.h5` | paired-file rows 0-8,191 | the `METADATA_PARAMS_MMU` columns found |
| `downstream_legacy_provabgs_S.h5` | paired-file rows listed in `leagcy_train_overlap_df.csv`, then `leagcy_eval_overlap_df.csv`; rows with any missing label dropped | `legacy_object_id` (bytes) + the PROVABGS columns |
| `downstream_neighbors_S.h5` | first 4,096 `NeighborsSimpleDataset` rows, shuffled (torch generator, seed 42) | `idx`, `index_mmu` and every numeric column of the neighbours file |

`--datasets` selects a subset (default `mmu,legacy_provabgs,neighbors`). Without `--suffix`, the
suffix is the name of the checkpoint's grandparent directory (for a `training.train` checkpoint,
the timestamp folder). Each file is written by `save_downstream_h5_all_variants` (gzip level 4):

| Key | Shape | Content |
|-----|-------|---------|
| `hsc_encoder1`, `legacy_encoder1` | (n, L) | `encoder_1` (physics) tokens of the HSC / Legacy view, flattened |
| `hsc_encoder2`, `legacy_encoder2` | (n, L) | `encoder_2` (instrument) tokens, flattened |
| `hsc_legacy_encoder1`, `hsc_legacy_encoder2` | (n, 2L) | HSC and Legacy concatenated |
| `<name>_untrained` (6 keys) | as above | same encoders in an untrained model |
| `<name>_random` (6 keys) | as above | float32 N(0, 1) noise (seed `--seed`, default 42) |
| `labels/<col>` | (n, ...) | one dataset per label column; floats as float32 (the PROVABGS file keeps the FITS dtypes and stores bools as int8), strings as bytes |
| `attrs`: `embedding_names`, `num_examples`, `label_columns` | | the 6 names, n, label names |

`L = seq_len x cross_attention_dim`; for the paper model `L = 4 x 16 = 64`. The untrained model
has the checkpoint's own hyperparameters (with `lambda_geometric` set to 0) and is initialised
under `torch.manual_seed(--seed)`, so a rerun with the same seed gives the same `_untrained`
embeddings.

`python -m galaxy_counter.downstream.prepare_pixel_baseline` writes
`downstream_neighbors_baseline.h5` for the same 4,096 rows in a different (NumPy-shuffled)
order: `features/hsc` and `features/legacy` (n, 8) hold the per-band [mean, std] over the
pixels of the raw 160x160 image (first 4 bands); `features/hsc_legacy` (n, 16) concatenates
them; `labels/<col>` as above; attributes `num_examples`, `label_columns` and `feature_shapes`
(a JSON string).

**Probe CSV.** `python -m galaxy_counter.downstream.train_probes --suffix S` reads the three
files and writes `predict_all_S.csv`. Probes are MLPs (hidden layers 256 and 128) on
`hsc_legacy_encoder1` / `hsc_legacy_encoder2`, with a 90/10 split. Rows with non-finite targets
are dropped per task.

| `task` | File | Targets |
|--------|------|---------|
| `physics_mmu` | mmu | `SHAPE_E1`, `SHAPE_E2`, `SHAPE_R` |
| `instrument_mmu` | mmu | `EBV`, `a_g`, `a_i`, `a_r`, `a_y`, `a_z` |
| `physics_provabgs` | legacy_provabgs | `desi_Z`, `LOG_MSTAR`, `TAGE_MW`, `LOG_Z_MW`, `sSFR`, `hsc_g_extendedness_value`, `DEC` |
| `instrument_neighbors_legacy` | neighbors | `legacy_PSFSIZE_*`, `legacy_PSFDEPTH_*`, `legacy_GALDEPTH_*`, `legacy_NOBS_*` (G, R, I, Z) |
| `instrument_neighbors_hsc` | neighbors | `hsc_{i,r,z}_variance_value`, `hsc_{g,i,r,z}_psf_fwhm` |

`hsc_<b>_psf_fwhm` is computed at probe time as `2.355 * sqrt((shape11 + shape22) / 2) * 0.168`
arcsec from `hsc_<b>_sdssshape_psf_shape11/22`; it is not stored. Two-dimensional labels are
split into `<col>_0`, `<col>_1`, ...

CSV columns: `task`, `target`, `r2_physics`, `r2_instrument`, `r2_untrained`, `r2_random`,
`r2_mean`, `mae_physics`, `mae_instrument`, `mae_untrained`, `mae_random`, `mae_mean`. `physics`
and `instrument` are probes on the trained `encoder_1` and `encoder_2`; `untrained` and `random`
use the encoder that matches the task, from the untrained model and from the `*_random` noise
embeddings; `mean` predicts the training mean. An empty cell is NaN (no valid rows, or target
std below 1e-6). The probe MAEs are in standardised target units, `mae_mean` in the original
units. CSVs written before December 2026 have no `random` columns.

`downstream.train_probes_pixel_baseline` writes `predict_baseline.csv` (`task`, `target`,
`r2_baseline`, `mae_baseline`, `r2_mean`, `mae_mean`; the two neighbours tasks).
`downstream.plot_r2 --suffix S` writes `predict_all_S_plot_v2.png`. The contrastive baseline
(`baselines/contrastive`) writes the same layouts into `<output_dir>/contrastive_downstream`,
adds `downstream_hsc_provabgs_S.h5`, and names its CSV `predict_all_contrastive_S.csv`.

## 6. Retrieval latents

`python -m galaxy_counter.retrieval.build_latents --checkpoint CKPT --suffix S` encodes the
first `--max-examples` (default 200,000) `NeighborsSimpleDataset` rows in row order and writes
`<output_dir>/retrieval/neighbor_latents_S.h5` (or `--output`), gzip level 4:

| Key | Shape | Dtype | Content |
|-----|-------|-------|---------|
| `idx` | (n,) | int64 | 0 .. n-1 |
| `index_mmu` | (n,) | int64 | row in the neighbours HDF5 (to load images) |
| `physics_embedding` | (n, L) | float32 | `encoder_1(HSC)`, flattened |
| `instrument_embedding` | (n, L) | float32 | `encoder_2(HSC)` |
| `legacy_physics_embedding` | (n, L) | float32 | `encoder_1(Legacy)` |
| `legacy_instrument_embedding` | (n, L) | float32 | `encoder_2(Legacy)` |
| `attrs`: `num_examples`, `checkpoint`, `module` | | | n, checkpoint path, module name |

`retrieval.search` reads this file and writes `query_<idx>.png`. In batch mode
(`--batch-start` / `--batch-end`) it also appends one row per query to `neighbors_summary.csv`:
the retrieved indices and their source survey in each of the four latent spaces, and counts of
items retrieved from the other survey (`num_*_cross`, `total_cross`). The contrastive baseline
writes `<output_dir>/contrastive_retrieval/contrastive_neighbor_latents_S.h5` with the same keys
but no `module` attribute.

## 7. `data/metadata/*.csv`

These row maps link rows of the paired 48x48 file to catalogue IDs. The `leagcy` spelling in two
file names is a typo kept on purpose, because the code uses those names.

| File | Rows | `TARGETID` matched against | Used by |
|------|------|----------------------------|---------|
| `leagcy_train_overlap_df.csv` | 3,437 | `legacy_object_id` in `provabgs_train_fits` (brick-object IDs such as `1483p015-11875`) | `prepare_embeddings`, contrastive baseline |
| `leagcy_eval_overlap_df.csv` | 839 | `legacy_object_id` in `provabgs_eval_fits` | same |
| `hsc_train_overlap_df.csv` | 2,709 | `hsc_object_id` in `hsc_provabgs_train_fits` (integer HSC IDs) | contrastive baseline only |

Columns: `TARGETID`; `file_idx` (number of the source parquet shard); `parquet_file` (shard
name, e.g. `train-00262-of-00396.parquet`); `row_in_file`; and `abs_index`, the global row
number matched against the `indices` dataset of the paired file.

## 8. The batch contract

Every training dataset returns `(target, samegal, sameins, metadata)` per item
(`NeighborsPrecomputedDataset` also returns the stored mask: `(target, samegal, sameins, mask, metadata)`). A collate
function stacks the items into the 5-tuple the model trains on:

| Element | Shape | Dtype | Content |
|---------|-------|-------|---------|
| `target` | (B, C, H, W) | float32 | the image to generate (x1 in the flow-matching loss) |
| `samegal` | (B, C, H, W) | float32 | same object, other instrument -> `encoder_1` (physics) |
| `sameins` | (B, K, C, H, W) | float32 | other objects, same instrument as `target` -> `encoder_2` (instrument); zero-padded |
| `masks` | (B, K) | bool | True = real neighbour; tokens of padded neighbours are zeroed |
| `metadata` | list of B dicts | | see below |

`collate_neighbors` pads K to the largest neighbour count in the batch. `simple_collate`
(precomputed mode) stacks the fixed K stored in the shards. With the paper config, B = 64 per
GPU, C = 4, H = W = 48 and K <= 5. The model also accepts the 4-tuple without `masks`; every
neighbour then counts as real.

| Metadata key | Type | Meaning | Present in |
|--------------|------|---------|------------|
| `anchor_survey` | str | instrument of `target` and `sameins` | all modes |
| `idx` | int | anchor position in the dataset | all modes |
| `num_same_instrument` | int | number of real neighbours (`masks[i].sum()`) | all modes |
| `row` | int | HDF5 row of the anchor | `generic` only |

The model reads only `anchor_survey`, for per-survey loss logging, validation metrics and plot
labels. It never enters the loss.

## 9. Training run directory

`python -m galaxy_counter.training.train --config CONFIG` creates one directory per run,
`<checkpoint_dir>/<run.name>/<stamp>/`, where `checkpoint_dir` is `run.checkpoint_dir`, or the
paths key `checkpoint_dir` when that is null. `<stamp>` is the start time `YYYY-MM-DD_HHMMSS`
(`_1`, `_2`, ... appended if it already exists), or `job<SLURM_JOB_ID>.<SLURM_STEP_ID>` when
`srun` starts one task per GPU. All DDP ranks share it, and only rank 0 writes `config.yaml`. A
run started with `run.resume_from` gets a new directory.

```text
<run.name>/<stamp>/
  config.yaml                      resolved config (DEFAULTS + YAML + --set), model.figures_dir filled in,
                                   data.norm: auto replaced by the measured values (generic mode)
  checkpoints/
    best-epoch=EE-step=N.ckpt      lowest val/loss (one kept)
    latest-step=N.ckpt             every trainer.checkpoint_every_n_steps (one kept)
  figures/
    umap_latent_space_stepN.png              when model.num_umap_batches > 0
    val_sample_grid_stepN.png                only when the logger is not wandb
    val_sample_grid_row_scaled_stepN.png     only when the logger is not wandb
  logs/version_0/metrics.csv, hparams.yaml   logger.kind: csv
  wandb/                                     logger.kind: wandb
```

Checkpoints are PyTorch Lightning files: `state_dict` plus `hyper_parameters` (the
`ConditionalFlowMatchingModule` arguments). Load them with
`galaxy_counter.models.flow_matching.load_checkpoint(path)` or
`galaxy_counter.downstream.embed.load_model(path)`. Both also load the paper checkpoints trained
with the research code. Config keys: [training.md](training.md). Model: [architecture.md](architecture.md).
