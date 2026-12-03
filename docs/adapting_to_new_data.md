# Adapting the method to new data

This guide applies the model to a new problem: two telescopes, two cameras, two
microscopes, two satellites, or any two instruments that observe overlapping sets of
objects. It goes from raw arrays to a trained model and a probe table. For a worked
version on toy data, see [notebook 03](../notebooks/03_bring_your_own_data.ipynb); the
toy survey (`python -m galaxy_counter.data.synthetic --out outputs/toy/toy_survey.h5`)
and `configs/train_toy.yaml` are a complete small example of every step.
Background: [architecture.md](architecture.md) (the model),
[data_format.md](data_format.md#3-generic-two-instrument-layout) (the file layout),
[training.md](training.md) (the training CLI), [evaluation.md](evaluation.md) (probes).

| Step | What you do | Tool |
|---|---|---|
| 0 | Check that the method fits | this page |
| 1 | Collect paired observations | your own code |
| 2 | Bring both instruments to a common format | your own code; `data/preprocessing.py`, `data/transforms.py` as reference |
| 3 | Build the same-instrument neighbour index | `galaxy_counter.data.neighbor_index` |
| 4 | Write one HDF5 file | `galaxy_counter.data.generic.save_generic_h5` (example below) |
| 5 | Check the file | `python -m galaxy_counter.data.generic --check FILE` |
| 6 | Choose the normalisation | `data.norm: auto` or `compute_norm_stats` |
| 7 | Configure, smoke-test and train | `python -m galaxy_counter.training.train` |
| 8 | Evaluate with probes and controls | `galaxy_counter.downstream.embed`, `.probe` |
| 9 | Diagnose weak or leaky latents | this page |

## 0. Is the method a fit?

The model reconstructs an image of an object as seen by one instrument from two inputs:
the same object seen by the *other* instrument (encoder 1, "physics"), and up to `k`
*other* objects seen by the *same* instrument under the same conditions (encoder 2,
"instrument"). The split into a physics latent and an instrument latent comes only from
this choice of inputs ([architecture.md](architecture.md#what-each-input-can-provide)).
You therefore need:

1. **Overlapping observations.** A set of objects observed by both instruments. These
   pairs are the training anchors. Objects seen by only one instrument are still useful
   as neighbours.
2. **A notion of "same conditions".** For each observation, a way to find other objects
   observed by the same instrument under the same conditions: nearby on the sky, same
   exposure, same night, same detector, same slide or plate, same satellite scene. Sky
   neighbours assume conditions vary smoothly on the sky, as in a coadd (stacked image);
   if they jump between exposures or tiles, group by exposure or tile (step 3).
3. **Variation.** Conditions must vary across the data (otherwise there is nothing for
   the instrument latent to learn), and so must the objects.
4. **A common image format.** Both instruments must give images with the same channel
   count and the same square size (step 2).

| Domain | Instruments A / B | Object | "Same conditions" key |
|---|---|---|---|
| Astronomy (the paper) | HSC / Legacy Survey | galaxy | sky position within 0.05 deg |
| Microscopy | two microscopes or staining protocols | cell or tissue region | slide, plate or session |
| Remote sensing | two satellites or sensors | ground patch | acquisition (scene, date) |

Only the HSC x Legacy case (and the toy survey) has been tested with this code; the
other rows show how the requirements map to other settings.

**Things the method cannot separate.** Whatever changes between the two observations of
the same object (a variable star, a field that changed between two satellite passes)
can be explained by neither encoder, so the model learns its average. Keep the time gap
short or accept this. Quantities shared by the target and its neighbours *and* visible
to the other instrument (for example Galactic extinction, which depends on sky position)
can end up in either latent.

**Only one instrument?** Encoder 1 must see the object through a view whose conditions
differ from the target's. Two exposures of the same object by the same instrument,
taken under different conditions, can play the roles of A and B: give them two survey
names and build neighbours per exposure. This has not been tested here. With a single
image per object the method does not apply as it is.

## 1. Get paired data

- **Cross-match** the two catalogues by position (or by object id). The HSC x Legacy
  pairs came from the public HuggingFace dataset `Smith42/legacysurvey_hsc_crossmatched`
  (1.0 arcsec matching radius).
- **Keep single-instrument objects.** They extend the neighbour pool. The HSC x Legacy
  file has 103,741 pairs, 262,965 HSC-only rows and 101,491 Legacy-only rows.
- **Centre** both views on the same point of the object. A random offset between the
  two views cannot be predicted from either input, so it blurs the reconstructions.
- **Keep catalogue columns** for evaluation: physical properties (size, shape, flux,
  colour, redshift) *and* observing conditions per instrument (PSF size, depth, noise,
  exposure time). Step 8 needs both kinds.

## 2. Common format and preprocessing

The training CLI's generic mode applies only normalisation (step 6), so store images
already preprocessed. Hard constraints ([architecture.md](architecture.md#constraints)):
the same channel count `C` and the same square size `H x W` for both instruments, with
`H` divisible by 8 (the UNet halves the resolution three times). Prefer `H >= 32`: the
ResNet-18 encoders output `ceil(H/32)^2` tokens, so 32 px gives 1 token, 48 px (the
paper) and 64 px give 4, 96 px gives 9.

The HSC x Legacy pipeline (`preprocess_raw_image` in `data/neighbors.py`, then a channel
selection in the dataset classes there) does, in this order:

| Step | HSC x Legacy | For your data |
|---|---|---|
| Centre crop | 160 px stamps to 48 px (`CenterCrop`) | crop to a size that covers the object plus some background |
| Clamp outliers | per-band symmetric clip at `BAND_CENTER_MAX` (e.g. `HSC-G: 80`; Legacy uses the `DES-*` entries, e.g. `DES-Z: 25`; raw survey units) | choose per-channel limits that cut saturated pixels and cosmic rays but keep real sources |
| Match flux scales | divide HSC by `10**((27 - 22.5) / 2.5)` (zeropoint 27 to the Legacy 22.5 scale, `RescaleToLegacySurvey`) | put both instruments in the same physical units where possible |
| Compress the range | `arcsinh(x / 0.01) * 0.01 * 10` (`RangeCompress`) | linear below the softening (0.01), logarithmic above; sign-preserving, so noise stays symmetric. A softening near the per-pixel noise level keeps noise linear and compresses bright cores |
| Match the field of view | Legacy pixels are 0.262 arcsec, HSC 0.168: `zoom_legacy_image(x, factor=0.64)` crops the central `round(0.64 * 48) = 31` Legacy pixels and bilinearly upsamples them back to 48 | apply the same zoom with `factor = fine pixel scale / coarse pixel scale` to the coarser instrument, or resample both onto a common grid |
| Normalise | `(x - mean) / std` with `NORM_DICT` | step 6 |
| Select channels | drop the HSC y band; both keep g, r, i, z | keep corresponding channels at the same index; pad with zero channels if one instrument has fewer |

- **Compress the dynamic range; do not skip this step.** The training CLI only applies
  `(x - mean) / std` with one scalar pair per instrument. With linear fluxes, the bright core
  of a compact galaxy sits tens of standard deviations above the sky, a handful of pixels
  dominate the loss, and training is unstable. An arcsinh stretch `s * arcsinh(x / s)` is
  linear for `|x|` below the softening `s` and logarithmic above it. The toy writer applies
  `0.1 * arcsinh(x / 0.1)` by default (`write_generic_h5(..., asinh_softening=0.1)`; the value
  is stored as the file attribute `asinh_softening`); the HSC x Legacy pipeline uses
  `RangeCompress` (the row above). Record the softening you use, to invert it later.
- Replace NaN and inf with 0 (the checker flags non-finite pixels, but only in a random
  sample of rows). Masked or bad pixels are reproduced by the model like any other pixel.
- Do **not** normalise each image by itself (for example dividing by its maximum). It
  removes the object's brightness and the instrument's noise level, which the two
  latents are supposed to carry.
- Write the views of missing objects as zeros (`has_a` / `has_b` False).

A minimal NumPy version for one instrument (raw stamps `(N, C, H0, W0)`, per-channel
limits `clip` of shape `(C,)`):

```python
import numpy as np

def preprocess(x, size, clip, flux_scale=1.0, soft=0.01):
    top, left = (x.shape[2] - size) // 2, (x.shape[3] - size) // 2
    x = x[:, :, top:top + size, left:left + size]
    x = np.clip(x, -clip[None, :, None, None], clip[None, :, None, None]) / flux_scale
    return (np.arcsinh(x / soft) * soft * 10.0).astype(np.float32)
```

For the field-of-view zoom use `galaxy_counter.data.transforms.zoom_legacy_image`
(torch, `(C, H, W)` or `(N, C, H, W)`, any `factor`).

## 3. Build the neighbour index

For row `i`, `neighbor_idx_a[i]` lists other rows whose instrument-A view was taken
under the same conditions as row `i`'s A view; the same for B. Rules (the checker
enforces them):

- neighbours of A must have an A image: pass `candidate_mask=has_a` (and `has_b` for B);
- a row is never its own neighbour (both functions below guarantee it);
- `-1` marks empty slots; neighbours need not have both views.

`galaxy_counter.data.neighbor_index` has two builders:

```python
from galaxy_counter.data.neighbor_index import group_neighbors, sky_neighbors

# Sky k-nearest neighbours within a radius, nearest first; (N, K) int64 and float32 degrees.
nb_a, dist_a = sky_neighbors(ra, dec, k=20, radius_deg=0.05, candidate_mask=has_a)
# Up to K random other members of the same group (exposure, night, tile, slide, scene).
nb_a = group_neighbors(exposure_id_a, k=20, candidate_mask=has_a, seed=0)
```

- **Radius.** Small enough that conditions are nearly constant inside it, large enough
  that most objects get several neighbours. The HSC x Legacy file used 0.05 deg and kept
  up to 100 neighbours.
- **Slots.** Store more slots than you train with. Training uses the first
  `data.max_neighbors` valid entries (5 in the paper), so order matters: `sky_neighbors`
  sorts by distance, `group_neighbors` is in random order. Build `nb_a` from A's group
  ids and `nb_b` from B's: their conditions differ.
- **Never build neighbours from image similarity.** Similar-looking images are similar
  objects, so the instrument branch would receive physics.

To combine both (nearby on the sky *and* in the same exposure or tile):

```python
def sky_neighbors_in_group(ra, dec, group, k, radius_deg, candidate_mask):
    idx = np.full((len(ra), k), -1, dtype=np.int64)
    for g in np.unique(group):
        rows = np.flatnonzero(group == g)
        sub, _ = sky_neighbors(ra[rows], dec[rows], k, radius_deg, candidate_mask[rows])
        idx[rows] = np.where(sub >= 0, rows[np.maximum(sub, 0)], -1)
    return idx
```

**Sanity check.** If you have a condition column (say PSF size of A), neighbours should
agree on it much better than random rows. If the two numbers are close, the neighbours
carry no information about conditions and the instrument latent will be weak.

```python
ok = nb_a[:, :5] >= 0
d_nb = np.nanmean(np.abs(psf_a[np.maximum(nb_a[:, :5], 0)] - psf_a[:, None])[ok])
rand = np.random.default_rng(0).choice(np.flatnonzero(has_a), size=(len(psf_a), 5))
d_rand = np.nanmean(np.abs(psf_a[rand] - psf_a[:, None]))
print(f"neighbours differ by {d_nb:.3g}, random rows by {d_rand:.3g}")
```

## 4. Write the generic HDF5

One row per object, in the layout of
[data_format.md](data_format.md#3-generic-two-instrument-layout). Every `(N,)` numeric
or bool dataset except `has_a`/`has_b` becomes a probe label; store categories as integer
codes (string columns are ignored).

```python
import numpy as np
from galaxy_counter.data.neighbor_index import sky_neighbors

# Inputs, one row per object (rows seen by only one instrument are welcome):
#   images_a, images_b: (N, C, H, W) preprocessed arrays (step 2)
#   has_a, has_b:       (N,) bool, which views exist
#   ra, dec:            (N,) degrees (or group ids, see step 3)
#   labels:             {name: (N,) numeric array}: ra, dec, physics and conditions
K = 20
nb_a, _ = sky_neighbors(ra, dec, K, radius_deg=0.05, candidate_mask=has_a)
nb_b, _ = sky_neighbors(ra, dec, K, radius_deg=0.05, candidate_mask=has_b)

def clean(x, has):
    x = np.where(np.isfinite(x), x, 0).astype(np.float32)
    x[~has] = 0
    return x

from galaxy_counter.data.generic import save_generic_h5

save_generic_h5("my_pairs.h5", clean(images_a, has_a), clean(images_b, has_b), nb_a, nb_b,
                has_a=has_a, has_b=has_b, survey_names=("inst_a", "inst_b"), labels=labels)
```

`save_generic_h5` writes exactly the datasets above with plain `h5py`; write the file
yourself if you prefer (`images_a`, `images_b`, `has_a`, `has_b`, `neighbor_idx_a`,
`neighbor_idx_b`, the `survey_names` attribute and one `(N,)` dataset per label).

The survey names become metric names (`val/mse_<name>`), plot labels and embedding keys
(`physics_<name>`). For data that does not fit in memory, create the image datasets with
`shape=(N, C, H, W), dtype="float32"` and fill them in blocks (`f["images_a"][i:j] = block`).
Leave them uncompressed: training reads single rows at random positions.

## 5. Check the file

```bash
python -m galaxy_counter.data.generic --check my_pairs.h5
```

It flags missing datasets, mismatched or non-square images, bad neighbour indices
(non-integer, out of range, self, or pointing to rows without that instrument's image)
and NaN/inf pixels (in up to 256 random rows per instrument). It reports the median
number of valid neighbours, the training anchors (both views and a neighbour on each
side), the label columns, and the `in_channels` and `image_size` to use. It exits with status 1 on any `error`.

## 6. Normalisation

`GenericNeighborsDataset` turns each image into `(x - mean) / std` with one scalar pair
per instrument. With `data.norm: auto` (the default) the training CLI calls
`compute_norm_stats(path)`, which measures them on up to 2,000 random rows per
instrument (seed 0), prints `[data] measured normalization: {...}`, and writes the values
into the run's `config.yaml` as `norm: {inst_a: [mean, std], inst_b: [mean, std]}`. To fix
them for later runs (for example on a grown file), copy that mapping into your config.

`compute_norm_stats` is deterministic for a given file, so evaluation code can call it
again and get the training values. Use the same `norm` everywhere the model sees
images. The generic dataset has no per-channel normalisation; if channels differ
strongly in scale, standardise them per channel when you write the file.

## 7. Configure and train

Copy `configs/train_toy.yaml` to `configs/train_mydata.yaml` and change:

| Key | Set to |
|---|---|
| `data.mode`, `data.path` | `generic`; your file (or `null` and the paths key `neighbors_h5`) |
| `data.max_neighbors` | neighbours per anchor (paper: 5); at most your stored `K` |
| `data.batch_size`, `data.num_workers` | batch per device; several workers for large files |
| `model.in_channels`, `cond_channels`, `image_size` | `C`, `C`, `H` |
| `model.model_channels`, `channel_mult`, `layers_per_block` | toy: `32`, `[1, 2, 2, 2]`, `1`; paper: `128`, `[1, 2, 4, 4]`, `2` (about 183M parameters). `model_channels` must be a multiple of 32; `channel_mult` needs exactly 4 entries |
| `model.cross_attention_dim` | token width `D` (paper: 16, so 4 tokens x 16 = 64 numbers per image at 48 px) |
| `model.lr`, `model.lr_schedule` | e.g. `1.0e-4` and `cosine` (the toy config's values). Write `1.0e-4`, not `1e-4` (YAML reads `1e-4` as a string). Do not use `paper` ([why](training.md#learning-rate-schedule)) |
| `model.encoder_zero_init_last` | the toy config sets `false`, because its 32 px stamps give one token; delete the line to get the paper default `true`, or keep `false`. Either way, build the untrained baseline with the same setting ([architecture.md](architecture.md#encoder-initialisation-zero_init_last)) |
| `trainer.num_steps`, `devices`, `precision` | your budget; `bf16-mixed` on recent GPUs, `32-true` on CPUs |

```yaml
# configs/train_mydata.yaml: one GPU, 4-channel 48 x 48 images
run: {name: mydata, seed: 0}
data: {mode: generic, path: data/my_pairs.h5, max_neighbors: 5, norm: auto,
       val_ratio: 0.05, batch_size: 64, num_workers: 4}
model:
  in_channels: 4
  cond_channels: 4
  image_size: 48
  model_channels: 128
  channel_mult: [1, 2, 4, 4]
  layers_per_block: 2
  cross_attention_dim: 16
  lr: 1.0e-4
  lr_schedule: cosine
  num_integration_steps: 100   # Euler steps for validation samples (paper: 250)
  num_umap_batches: 0          # >0 needs the viz extra
trainer: {num_steps: 100000, scale_steps_by_devices: false, devices: 1, precision: bf16-mixed,
          val_check_interval: 1000, limit_val_batches: 20, checkpoint_every_n_steps: 1000}
logger: {kind: csv}
```

```bash
# 1. print the resolved config (catches typos: unknown keys are errors)
python -m galaxy_counter.training.train --config configs/train_mydata.yaml --dry-run
# 2. a few steps with one validation pass up front (catches shape mismatches early);
#    add --set trainer.precision=32-true on a CPU
python -m galaxy_counter.training.train --config configs/train_mydata.yaml \
    --set run.name=mydata-smoke --set trainer.num_steps=20 --set trainer.num_sanity_val_steps=1 \
    --set trainer.limit_val_batches=2 --set model.num_integration_steps=5
# 3. the real run
python -m galaxy_counter.training.train --config configs/train_mydata.yaml
```

Runs go to `<checkpoint_dir>/<run.name>/<timestamp>/` ([details](data_format.md#9-training-run-directory)),
with `checkpoints/best-*.ckpt` (lowest `val/loss`) and `checkpoints/latest-*.ckpt`. Watch
`val/loss` and `val/mse`. SLURM: `scripts/slurm_train.sbatch` ([training.md](training.md#slurm)).

**Pre-baking (optional, large files).** If random HDF5 reads limit the speed, write the
finished batches once and train from them:

```bash
python -m galaxy_counter.data.shards_save --mode generic --source data/my_pairs.h5 \
    --out-dir data/my_shards --max-neighbors 5 --norm auto
python -m galaxy_counter.data.shards_merge --in-dir data/my_shards --out-dir data
python -m galaxy_counter.training.train --config configs/train_mydata.yaml \
    --set data.mode=precomputed --set data.path=data/train_neighbors.vds --set data.num_workers=0
```

Normalisation and `max_neighbors` are fixed at bake time, `data.random_neighbors` is not
available, and the `precomputed` mode loads the whole file into RAM in every GPU process:
`(2 + max_neighbors) x C x H x W x 4` bytes per sample
([training.md](training.md#pre-baking-shards)).

## 8. Evaluate

Probe each latent for your label columns, and compare with an untrained model of the
same architecture: random convolutional features already carry information.

```python
import numpy as np
import torch
from galaxy_counter.data.generic import GenericNeighborsDataset, compute_norm_stats
from galaxy_counter.downstream.embed import embed_generic_dataset, load_model
from galaxy_counter.downstream.probe import probe_table
from galaxy_counter.models.flow_matching import ConditionalFlowMatchingModule
from galaxy_counter.training.train import load_config
run_dir = "outputs/checkpoints/mydata/<timestamp>"
cfg = load_config(f"{run_dir}/config.yaml")           # the run's resolved config
path, norm = cfg["data"]["path"], cfg["data"]["norm"]   # norm: the measured values
if norm == "auto":                                     # runs from older versions stored "auto"
    norm = compute_norm_stats(path)
ds = GenericNeighborsDataset(path, max_neighbors=cfg["data"]["max_neighbors"], norm=norm)
a, b = ds.survey_names
model = load_model(f"{run_dir}/checkpoints/best-<...>.ckpt")
torch.manual_seed(0)                                   # untrained twin: same hyperparameters and init
untrained = ConditionalFlowMatchingModule(**dict(model.hparams)).eval()

idx = np.arange(min(5000, len(ds)))                    # the selected views are stacked in RAM
emb = embed_generic_dataset(model, ds, indices=idx)
emb0 = embed_generic_dataset(untrained, ds, indices=idx)
labels = {k: v[idx] for k, v in ds.labels(["size", "colour", "psf_a", "depth_a"]).items()}
table = probe_table({
    "physics": emb[f"physics_{a}"], "instrument": emb[f"instrument_{a}"],
    "physics (untrained)": emb0[f"physics_{a}"], "instrument (untrained)": emb0[f"instrument_{a}"],
}, labels)                                             # R^2 on a 10% held-out split; kind="ridge" is faster
print(table.round(2))
```

Use your own label names. Probe the conditions of instrument A with the embeddings of
the A views, and repeat with `b` for instrument B. A disentangled model predicts physical
properties from the physics latent better than the untrained baseline and better than
from the instrument latent, and the reverse for conditions. Also useful:

- **Random-neighbours control.** Train a second model with
  `--set data.random_neighbors=true --set run.name=mydata-random`. Each anchor then gets
  random rows of the same instrument instead of its neighbours. Reconstructions still
  work, but the instrument latent should predict local conditions clearly worse. If it
  does not, the neighbours were not adding information about conditions.
- **Cross-instrument match.** `python -m galaxy_counter.downstream.umap_latents
  --checkpoint RUN.ckpt --data data/my_pairs.h5 --layout generic` (needs the `viz` extra)
  maps both latents and reports the pair distance ratio: distance between the two views of
  one object over that between random objects. Well below 1 for the physics latent is good.
  From Python, `latent_umaps(emb, ds.survey_names)` and `plot_latent_umaps` take the `emb`
  dictionary above ([evaluation.md](evaluation.md#latent-maps-umap_latents)).
- **Re-observation.** `model.sample(physics_view, neighbours, masks)` with neighbours
  from another instrument or region should render the object under those conditions
  ([architecture.md](architecture.md#sampling), notebook 01).

The HSC x Legacy evaluation scripts (`prepare_embeddings -> train_probes -> plot_r2`)
are the earlier development pipeline and are specific to those catalogues; the paper's
final table came from a later evaluation that is not in this repository
([evaluation.md](evaluation.md)). For new data use `embed` and `probe` as above.

## 9. If a latent is weak or leaks

| Symptom | Likely causes and what to try |
|---|---|
| Instrument latent does not beat the untrained baseline on conditions | Neighbours do not share conditions (run the sanity check of step 3; shrink the radius or group by exposure). Conditions barely vary in the data. Few valid neighbours (checker median). Per-image normalisation removed the noise level. Training too short (`val/mse` still falling). |
| Physics latent does not beat the untrained baseline | The two views are not aligned: centring, field of view or flux scale differ (step 2). Training too short. Images of 32 px or less give a single token. |
| Physics latent predicts the *other* instrument's conditions | Partly expected: encoder 1 sees the other instrument's PSF and noise, and nothing removes them ([architecture.md](architecture.md#what-each-input-can-provide)). Options: `model.lambda_geometric > 0` (a Sinkhorn distance between the batch's physics embeddings of the targets and of their other-instrument views; needs the `geometric` extra; the paper used 0, so compare probes), a smaller `cross_attention_dim`, more variety of conditions. |
| Instrument latent predicts physics | Neighbours resemble the target (objects cluster, or neighbours chosen by image similarity). Use positions or ids, not image content, to choose neighbours. |
| Blurry or averaged samples | Misaligned or mis-zoomed views, or the object changed between the two observations. |
| Encoders learn slowly, especially on 32 px stamps | The encoders start with timm's `zero_init_last=True`: at initialisation each token depends on a sparse set of input pixels (a corner of a 32 px stamp). Try `--set model.encoder_zero_init_last=false`, which starts the residual branches active, and build the untrained baseline with the same setting ([architecture.md](architecture.md#encoder-initialisation-zero_init_last)). |
| Loss spikes or NaN, or reconstructions dominated by bright cores | Images stored in linear flux units. Apply the arcsinh range compression of step 2 and rewrite the file. |

Error messages (GroupNorm, unknown keys, shapes, BatchNorm): [training.md](training.md#troubleshooting).

## Checklist

- [ ] Two instruments, overlapping objects, a key for "same conditions" (step 0)
- [ ] Views centred alike; single-instrument rows and physics/condition columns kept
- [ ] Same `C` and square `H x W` for both instruments; `H` divisible by 8, ideally 32 or more
- [ ] Outliers clamped, flux scales matched, range compressed, fields of view matched, no NaN/inf
- [ ] Neighbours from rows with that instrument's image, never self, nearest first; sanity check passed
- [ ] `python -m galaxy_counter.data.generic --check FILE` prints `OK`
- [ ] Normalisation: `auto` records the measured values in the run's `config.yaml`; evaluate with those
- [ ] Config copied from `configs/train_toy.yaml`; channels, `image_size`, model size, `max_neighbors`, `lr_schedule: cosine`, `encoder_zero_init_last` set
- [ ] `--dry-run` and a 20-step smoke run pass before the real run
- [ ] Probe table against an untrained baseline, plus the random-neighbours control
