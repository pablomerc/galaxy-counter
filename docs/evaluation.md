# Evaluating and using a trained model

A trained model gives you three tools: a **physics encoder** (`model.encoder_1`, which sees an
object through the other instrument), an **instrument encoder** (`model.encoder_2`, which sees
other objects observed by the same instrument under the same conditions), and a **generator**
(`model.sample`). File layouts are in [data_format.md](data_format.md), and the model is
described in [architecture.md](architecture.md).

Run commands from the repository root. `<output_dir>` comes from `galaxy_counter.paths`
(`GALAXY_COUNTER_OUTPUT_DIR`, else `output_dir` in `configs/paths.yaml`, else `./outputs`;
`python -m galaxy_counter.paths` prints it). Train checkpoints with [training.md](training.md).
The paper checkpoints and the neighbours file are not distributed with this repository; they are
available from the authors on request.

## 1. Quick evaluation on any data

### Embeddings: `galaxy_counter.downstream.embed`

| Function | What it does |
|---|---|
| `load_model(checkpoint_path, map_location="cpu", **overrides)` | Loads a `ConditionalFlowMatchingModule` checkpoint (from this package or the paper) in eval mode via `models.flow_matching.load_checkpoint`. `overrides` replace stored hyperparameters, e.g. `num_integration_steps=50`. |
| `encode(model, images, pooling="flat", batch_size=256, device=None)` | Runs `encoder_1` and `encoder_2` without gradients on `(N, C, H, W)` images (or an iterable of batches) that are already normalised like the training data. Returns `(physics, instrument)` NumPy arrays of shape `(N, F)`. |
| `embed_generic_dataset(model, dataset, pooling="flat", batch_size=256, max_items=None, indices=None)` | Encodes both views of the anchors of a `GenericNeighborsDataset`: all of them, the first `max_items`, or the positions in `indices`. Returns `physics_<name>` and `instrument_<name>` for both survey names, plus `rows` (the anchors' file rows). |

Each encoder maps an image to `S` tokens of width `D = cross_attention_dim`, where
`S = ceil(H / 32)^2` for the ResNet-18 trunk. `pooling="flat"` concatenates the tokens (`S * D`
features, token position kept). `pooling="mean"` averages them (`D` features).

| Model | Input | Tokens `S x D` | `flat` | `mean` |
|---|---|---|---|---|
| paper (`configs/train_paper.yaml`) | 48 x 48 | 4 x 16 | 64 | 16 |
| toy (`configs/train_toy.yaml`) | 32 x 32 | 1 x 16 | 16 | 16 |

### Probes: `galaxy_counter.downstream.probe`

A *probe* is a small regressor trained on frozen embeddings to predict one catalogue property.
Its held-out R² measures how much of that property the embedding carries.

- `r2_probe(features, target, kind="mlp", test_fraction=0.1, seed=0)` drops rows with
  non-finite values and makes a random train/test split. It standardises features and target
  with training-split statistics, then fits `kind="mlp"` (scikit-learn `MLPRegressor`, one
  hidden layer of 128 units, `early_stopping=True`, `max_iter=500`) or `kind="ridge"`
  (`RidgeCV`, 13 alphas from 1e-3 to 1e3). It returns R² on the test rows: 1 is perfect, 0 is
  no better than the mean, and a negative value is worse than the mean.
- `probe_table(embeddings, labels, kind="mlp", seed=0)` runs `r2_probe` for every pair and
  returns a pandas DataFrame (rows: labels, columns: embeddings). Both run in seconds on a CPU.
  Section 2 uses a different (PyTorch) probe, so do not mix numbers from the two.

### Worked example: the toy survey

```bash
python -m galaxy_counter.data.synthetic --out outputs/toy/toy_survey.h5
python -m galaxy_counter.training.train --config configs/train_toy.yaml   # several minutes on 4 CPU cores
```

The toy config's 300 steps are a smoke test: the code below runs, but the steps are too few to
expect a clear difference between the trained and untrained columns. Train longer before you
read the table, e.g. on a GPU with `--set trainer.num_steps=3000`
([notebook 01](../notebooks/01_quickstart.ipynb) shows the probes after a 3000-step GPU run).

```python
import torch
from galaxy_counter.data.generic import GenericNeighborsDataset, compute_norm_stats
from galaxy_counter.downstream.embed import embed_generic_dataset, load_model
from galaxy_counter.downstream.probe import probe_table
from galaxy_counter.models.flow_matching import ConditionalFlowMatchingModule

h5 = "outputs/toy/toy_survey.h5"
model = load_model("outputs/checkpoints/toy/<timestamp>/checkpoints/best-epoch=EE-step=N.ckpt")
dataset = GenericNeighborsDataset(h5, norm=compute_norm_stats(h5))   # = data.norm: auto

torch.manual_seed(0)                                   # baseline: same hyperparameters, untrained
untrained = ConditionalFlowMatchingModule(**model.hparams).eval()

emb = embed_generic_dataset(model, dataset)            # flat pooling, every anchor
emb0 = embed_generic_dataset(untrained, dataset)
labels = dataset.labels(["true_size", "true_axis_ratio", "true_colour", "psf_a", "noise_a"])

a = dataset.survey_names[0]                            # "survey_a"
table = probe_table({
    "physics": emb[f"physics_{a}"], "instrument": emb[f"instrument_{a}"],
    "physics (untrained)": emb0[f"physics_{a}"], "instrument (untrained)": emb0[f"instrument_{a}"],
}, labels, kind="mlp")
print(table.round(2))
```

`dataset.labels(keys)` returns the columns for every anchor, in dataset order. If you use
`indices` or `max_items`, slice the labels the same way. For arrays that are not in a generic
HDF5 file, normalise them and call `encode(model, images)`. Raw HSC or Legacy stamps (160 x 160,
as in the neighbours file) need the training preprocessing first:

```python
from galaxy_counter.data.neighbors import preprocess_raw_image
hsc = torch.stack([preprocess_raw_image(im, "hsc", 48)[:4] for im in raw_hsc])           # each (5, 160, 160)
legacy = torch.stack([preprocess_raw_image(im, "legacy", 48)[:4] for im in raw_legacy])  # each (4, 160, 160)
```

### Reading a probe table

| Property | Examples | R² from physics latent | R² from instrument latent |
|---|---|---|---|
| physical (shared by both instruments) | size, shape, colour, redshift, stellar mass | high | low |
| observing conditions (shared by neighbours) | PSF size, depth, noise level, number of exposures | low | high |

- **Compare with an untrained model of the same architecture.** Random convolutional features
  already carry a lot of information, so a high R² alone means little. Look at the gain over the
  untrained column and at the contrast between the two latents.
- **Which untrained model.** With `encoder_zero_init_last=True` (the paper setting) an untrained
  encoder's tokens see only a sparse grid of pixels away from the stamp centre, so its probes are
  close to zero and it is a weak baseline. For a fairer baseline also build a twin with
  `encoder_zero_init_last=False` (every pixel visible): on the paper model's colour probe it reaches
  R² 0.69-0.80 against 0.35-0.45 for the default twin (notebook 04).
- **Leakage** shows up off the diagonal: a physics latent that predicts PSF size, or an
  instrument latent that predicts galaxy size.
- Some values belong to the sky position, not the object. Sky neighbours share Galactic
  extinction (`EBV`, `a_*`), and the development pipeline counts it as an instrument task.

### Latent maps: `umap_latents`

`galaxy_counter.downstream.umap_latents` draws the paper's latent-space figure: for each latent
(physics and instrument), one joint 2-D UMAP of the embeddings of *both* views of every object,
so each object appears twice, once per instrument. Points are coloured by instrument, and a few
objects are joined by a line between their two views. In a disentangled model the two
instruments' clouds overlap in the physics map, and separate in the instrument map. Optionally a
second row colours the same maps by a catalogue column. It needs the `viz` extra
(`pip install -e ".[viz]"`); the first call is slow because numba compiles UMAP.

The figure also reports the *pair distance ratio* of each latent: the mean distance between the
two views of the same object divided by the mean distance between views of random different
objects, computed in the full embedding space (not in the 2-D map). Well below 1 means the
latent matches an object across instruments; about 1 or above means it does not. A good physics
latent gives a ratio well below 1; an instrument latent that carries nothing about the object or
its position on the sky gives a ratio near 1.

Command line:

```bash
# generic two-instrument file (e.g. the toy survey and a checkpoint trained on it)
python -m galaxy_counter.downstream.umap_latents --checkpoint run.ckpt \
    --data outputs/toy/toy_survey.h5 --layout generic --color-by true_size

# the HSC x Legacy neighbours file (--data defaults to the paths key neighbors_h5)
python -m galaxy_counter.downstream.umap_latents --checkpoint model.ckpt \
    --layout hsc_legacy --n 4096 --color-by legacy_PSFSIZE_G --out outputs/umap/umap_hsc_legacy.png
```

It prints the two ratios and saves the figure (default `<output_dir>/umap/umap_<layout>.png`).
Other flags: `--n` (objects, default 4,096; each appears once per instrument), `--pooling flat|mean`,
`--n-pairs 12` (objects joined across instruments), `--seed 0` (object subset and highlighted
pairs), `--umap-seed 42`, `--save-npz` (also save the 2-D coordinates and the ratios next to the
figure), `--device`. With `--layout generic` the images are normalised with
`compute_norm_stats(--data)`, which gives the training values for `data.norm: auto` on the same
file.

From Python, continuing the toy example above (`emb` and `dataset` from there):

```python
from galaxy_counter.downstream.umap_latents import latent_umaps, pair_distance_ratio, plot_latent_umaps

umaps = latent_umaps(emb, dataset.survey_names)        # joint UMAP per latent, both views of each object
print(umaps["ratios"])                                 # {"physics": ..., "instrument": ...}
size = dataset.labels(["true_size"])["true_size"]      # one value per anchor, same order as emb
fig = plot_latent_umaps(umaps, n_pairs=12, color_by=size, color_label="true_size")
fig.savefig("outputs/umap_toy.png", dpi=150)

a, b = dataset.survey_names                            # the ratio alone, without UMAP
print(pair_distance_ratio(emb[f"physics_{a}"], emb[f"physics_{b}"]))
```

`latent_umaps(embeddings, survey_names, seed=42, n_neighbors=15, min_dist=0.1)` expects the keys
`physics_<name>` and `instrument_<name>` for both names, with row `i` the same object in every
array (the output of `embed_generic_dataset`). It returns the 2-D coordinates per latent and
instrument and the ratios. For the HSC x Legacy file, `embed_hsc_legacy` picks `n` random
cross-matched objects, applies the training preprocessing and returns embeddings in that form:

```python
from galaxy_counter.downstream.umap_latents import embed_hsc_legacy

emb, labels, rows = embed_hsc_legacy(model, neighbors_h5, n=4096, label_keys=["legacy_PSFSIZE_G"])
umaps = latent_umaps(emb, ("hsc", "legacy"))
fig = plot_latent_umaps(umaps, ["HSC", "Legacy"], color_by=labels["legacy_PSFSIZE_G"],
                        color_label="legacy_PSFSIZE_G")
```

`color_by` takes one value per object (both views get the same colour) or a pair
`(values_a, values_b)` for properties that differ per instrument, such as each view's PSF size.

## 2. The HSC x Legacy development pipeline

> **Caveat.** This is the earlier development pipeline. It evaluates on an 8,192-galaxy paired
> subset (called MMU in the code), on PROVABGS x Legacy, and on 4,096 objects of the neighbours
> file. The final downstream table in the paper came from a later, unified evaluation on one set
> of 5,469 cross-matched galaxies, run with the research code. That evaluation is not part of
> this repository, and this pipeline does not reproduce the paper table.

| `--datasets` entry | Objects | `paths` keys needed |
|---|---|---|
| `mmu` | rows 0-8,191 of the paired 48 x 48 file | `mmu_images_h5`, `mmu_metadata_h5` |
| `legacy_provabgs` | paired-file rows in `data/metadata/leagcy_{train,eval}_overlap_df.csv` with PROVABGS labels | `mmu_images_h5`, `provabgs_train_fits`, `provabgs_eval_fits`, `metadata_dir` (default `data/metadata`) |
| `neighbors` | first 4,096 cross-matched rows (`source_type == 0`) of the neighbours file | `neighbors_h5` |

```bash
python -m galaxy_counter.downstream.prepare_embeddings --checkpoint model.ckpt --suffix mymodel \
    --output-dir outputs/downstream --datasets mmu,legacy_provabgs,neighbors
python -m galaxy_counter.downstream.train_probes --suffix mymodel --output-dir outputs/downstream
python -m galaxy_counter.downstream.plot_r2 --suffix mymodel --output-dir outputs/downstream
```

**Step 1: embeddings.** Flags: `--checkpoint` (required), `--suffix` (default: the checkpoint's
grandparent directory, i.e. the timestamp folder of a `training.train` run), `--output-dir`
(default `<output_dir>/downstream`), `--batch-size 256`, `--seed 42` (seeds the untrained
model and the random embeddings), `--datasets`. `--module` is kept for old commands and always
loads `models.flow_matching`. The script uses `cuda:0` when available. It does not need
geomloss unless the checkpoint itself was trained with `lambda_geometric > 0`.

Each `downstream_<dataset>_<suffix>.h5` holds labels and six flattened embeddings:
`hsc_encoder1`, `hsc_encoder2`, `legacy_encoder1`, `legacy_encoder2` (64 features for the paper
model) and `hsc_legacy_encoder1/2` (HSC and Legacy concatenated, 128). Each comes from the
checkpoint, from an untrained model (`_untrained`: the checkpoint's own hyperparameters,
initialised under `torch.manual_seed(--seed)`, with `lambda_geometric` set to 0) and as
N(0, 1) noise of the same shape (`_random`, seeded with `--seed`). The paired file is already
preprocessed. HSC is normalised with `NORM_DICT["hsc"]`, and Legacy is zoomed and normalised
with `NORM_DICT["legacy_zoom"]`. Neighbours-file stamps go through `preprocess_raw_image`.

**Step 2: probes.** Flags: `--suffix` (required), `--output-dir`, `--seed 42`, `--no-gpu`. It
needs all three files.

| Task | File | Untrained and random probes on | Targets |
|---|---|---|---|
| `physics_mmu` | mmu | physics | `SHAPE_E1`, `SHAPE_E2`, `SHAPE_R` |
| `instrument_mmu` | mmu | instrument | `EBV`, `a_g`, `a_i`, `a_r`, `a_y`, `a_z` |
| `physics_provabgs` | legacy_provabgs | physics | `desi_Z`, `LOG_MSTAR`, `TAGE_MW`, `LOG_Z_MW`, `sSFR`, `hsc_g_extendedness_value`, `DEC` |
| `instrument_neighbors_legacy` | neighbors | instrument | `legacy_PSFSIZE_*`, `legacy_PSFDEPTH_*`, `legacy_GALDEPTH_*`, `legacy_NOBS_*` (G, R, I, Z) |
| `instrument_neighbors_hsc` | neighbors | instrument | `hsc_{i,r,z}_variance_value`, `hsc_{g,i,r,z}_psf_fwhm` |

- **Input**: the trained `hsc_legacy_encoder1` (physics) and `hsc_legacy_encoder2`
  (instrument), both probed for every task. `hsc_<b>_psf_fwhm` is derived as
  `2.355 * sqrt((shape11 + shape22) / 2) * 0.168` arcsec from `hsc_<b>_sdssshape_psf_shape11/22`.
- **Model**: one MLP per task and input embedding predicts all of the task's standardised targets. Each hidden layer
  is `Linear -> LayerNorm -> GELU -> Dropout(0.2)`, with sizes 256 and 128.
- **Training**: SmoothL1 loss (beta 1), AdamW (lr 1e-3, weight decay 1e-2), cosine schedule over
  100 epochs, gradient clipping 1.0, batch 64. Training runs at most 100 epochs and stops early
  when the validation loss has not improved for 20 epochs. The best checkpoint by validation loss is kept.
- **Split**: rows with any non-finite target of the task are dropped, then a random 90/10 split
  (`--seed`). The same 10% drives early stopping and gives the reported R²; there is no separate test set.
- **Output**: `predict_all_<suffix>.csv` with columns `task`, `target`, `r2_physics`,
  `r2_instrument`, `r2_untrained`, `r2_random`, `r2_mean` and the matching `mae_*`. `random`
  probes the `_random` N(0, 1) embeddings (a floor: a probe that can only fit noise), and `mean`
  is the training-mean prediction. Probe MAEs are in standardised units, while `mae_mean` is
  in original units. Lightning writes `lightning_logs/` in the current directory.

**Step 3: plot.** `plot_r2` writes `predict_all_<suffix>_plot_v2.png`: bars for the physics
latents, instrument latents and untrained model, in three groups (Physics, Legacy Prop., HSC
Prop.). It drops `DEC` and averages the bands of multi-band targets. The y axis starts at -0.05, so strongly negative
R² values are cut off, and NaN values are drawn as 0. Always pass `--suffix`: the default,
`zdim16_nogeom_neighbors`, is an old run name.

**Pixel-statistics baseline.** This baseline needs no model. It uses the per-band mean and
standard deviation of the raw 160 x 160 stamps (first 4 bands): 8 numbers per survey, 16 for
both. An instrument latent that does not beat these 16 numbers on PSF and depth has learned little.

```bash
python -m galaxy_counter.downstream.prepare_pixel_baseline --output-dir outputs/downstream
python -m galaxy_counter.downstream.train_probes_pixel_baseline --output-dir outputs/downstream
```

The first command writes `downstream_neighbors_baseline.h5`. The second trains the same MLP on
the 16 features for the two neighbours tasks and writes `predict_baseline.csv` (`r2_baseline`,
`mae_baseline`, `r2_mean`, `mae_mean`); it accepts `--seed` and `--no-gpu`. The objects are the same
4,096 as in step 1, but in a NumPy-shuffled order, so the 90/10 split differs. Compare R²
values, not per-object predictions.

## 3. Retrieval in latent space

Retrieval finds a query galaxy's nearest neighbours in one latent space. HSC and Legacy
embeddings are searched together, so a result can come from either survey. For a disentangled
model, the physics-space neighbours of an HSC query should include its own Legacy counterpart and
similar-looking galaxies from both surveys. Its instrument-space neighbours should be stamps taken
under similar conditions, which are usually from the same survey.

```bash
python -m galaxy_counter.retrieval.build_latents --checkpoint model.ckpt --suffix mymodel
python -m galaxy_counter.retrieval.search --latents outputs/retrieval/neighbor_latents_mymodel.h5 \
    --index 5 --out outputs/retrieval/query_5.png
python -m galaxy_counter.retrieval.search --latents outputs/retrieval/neighbor_latents_mymodel.h5 \
    --batch-start 0 --batch-end 199 --out outputs/retrieval/query_results
python -m galaxy_counter.retrieval.plot_query --query-idx 80
```

- **`build_latents`** encodes the first `--max-examples` (default 200,000) cross-matched rows of
  the neighbours file, in order. It writes `<output_dir>/retrieval/neighbor_latents_<suffix>.h5`
  (or `--output`), with `idx`, `index_mmu` (the row in the neighbours file) and the flat
  `physics_embedding`, `instrument_embedding`, `legacy_physics_embedding` and
  `legacy_instrument_embedding`. Other flags: `--batch-size 256`, `--suffix` (default: the
  checkpoint's grandparent directory).
- **`search`** stacks HSC and Legacy into one space of `2N` points per latent and finds
  Euclidean nearest neighbours (scikit-learn), excluding the query. The figure shows 30
  neighbours in each of four rows: the HSC query in instrument and physics space, then the
  Legacy query. Red titles mark the query's own counterpart in the other survey; gold marks other
  cross-survey results. `--index` (default 10) is a position in the latents file; `--latents` may
  be omitted if `<output_dir>/retrieval` holds exactly one `neighbor_latents_*.h5`. With
  `--batch-start`/`--batch-end`, `--out` is a directory that gets `query_<i>.png` files, and each
  query appends a row (indices, surveys, cross-survey counts) to `neighbors_summary.csv` there.
  Rows are appended, so delete the CSV before a rerun.
- **`plot_query`** draws a compact 8 x 3 figure for one query from that CSV (HSC and Legacy
  blocks; columns Query / Physics NNs / Instrument NNs; physics ranks 1, 2, 3, 10 for HSC and
  1-4 for Legacy, instrument ranks 1-3; raw stamps centre-cropped to 64 x 64). Flags:
  `--query-idx` (required), `--summary-csv` (default
  `<output_dir>/retrieval/query_results/neighbors_summary.csv`, hence the batch `--out` above),
  `--neighbors-h5`, `--out` (default `query_<idx>_compact.png` in that same folder).

## 4. The contrastive baseline

The contrastive baseline (`baselines/contrastive`, see [architecture.md](architecture.md)) trains
two ResNet-18 encoders on the same batches with InfoNCE losses, and has no generator. Its
checkpoints are `DualEncoderContrastiveModule`, not `ConditionalFlowMatchingModule`. Load them with
`DualEncoderContrastiveModule.load_from_checkpoint`, never with `load_model` or `load_checkpoint`.
The embeddings are `model.encoder_galaxy(x)` and `model.encoder_instrument(x)`: one 256-d vector
per image, so pooling does not apply.

| Step | Command | Output |
|---|---|---|
| train | `python -m galaxy_counter.baselines.contrastive.train` | `<checkpoint_dir>/contrastive_baseline/dual-encoder-contrastive-resnet18_<YYYYmmdd_HHMMSS>/best-epoch=EE-step=N.ckpt` |
| latents | `python -m galaxy_counter.baselines.contrastive.build_latents --checkpoint CKPT --suffix S` | `<output_dir>/contrastive_retrieval/contrastive_neighbor_latents_S.h5` |
| search | `python -m galaxy_counter.baselines.contrastive.search --latents FILE --index 5` | `<output_dir>/contrastive_retrieval/query_5.png` |
| embeddings | `python -m galaxy_counter.baselines.contrastive.prepare_embeddings --checkpoint CKPT --suffix S` | four `downstream_*_S.h5` in `<output_dir>/contrastive_downstream` |
| probes | `python -m galaxy_counter.baselines.contrastive.train_probes --suffix S` | `predict_all_contrastive_S.csv`, one `predict_all_contrastive_S_<objective>.png` per objective |
| plot | `python -m galaxy_counter.baselines.contrastive.plot_r2 --suffix S` | `predict_all_contrastive_S_plot_v2.png` |

- **`train`** has no flags; its settings are constants at the top of the file. It reads pre-baked
  batches from `precomputed_h5` and uses 5% for validation, batch 64, 300,000 steps, lr 1e-4 and
  one device, with bf16-mixed precision on H100 and 16-mixed otherwise. It always logs to Weights &
  Biases (`pip install -e ".[wandb]"`; `WANDB_MODE=offline` keeps logs local) and draws validation
  UMAPs when `umap-learn` is installed. Its scheduler has the same construction as `lr_schedule: paper`
  ([training.md](training.md)).
- **`build_latents`** takes the same flags as the retrieval version (no `--module`). Its default
  suffix is the checkpoint's parent directory. **`search`** shows 10 neighbours per row. In batch
  mode it writes to `<output_dir>/contrastive_retrieval/query_results` by default, and
  `retrieval.plot_query --summary-csv` can read its CSV.
- **`prepare_embeddings`** adds `hsc_provabgs` (default
  `--datasets mmu,legacy_provabgs,neighbors,hsc_provabgs`), which needs `hsc_provabgs_train_fits`
  and `data/metadata/hsc_train_overlap_df.csv`. Its default suffix is the checkpoint file's stem,
  and its untrained model uses the checkpoint's own hyperparameters.
- **`train_probes`** needs all four files. It adds the task `physics_hsc_provabgs` (`sSFR`,
  `LOG_Z_MW`, `TAGE_MW`, `LOG_MSTAR`, `desi_Z`) and an `objective` CSV column, and uses the same
  MLP and split as section 2. **`plot_r2`** takes `--suffix` (default `contrastive_latest`),
  `--output-dir` and `--include-hsc-provabgs`.

## 5. Counterfactuals: re-observe an object under other conditions

`model.sample(cond_image_samegal, cond_image_sameins, masks=None, num_steps=None, x_noise=None)`
integrates the learned velocity from Gaussian noise with the Euler method, without gradients. It
renders the object in `cond_image_samegal` (its view through the *other* instrument) as the
instrument of the neighbours in `cond_image_sameins` would see it, under their conditions. To
re-observe an object, keep its other-instrument view and swap in neighbours from the target
instrument taken under the conditions you want. Use the same noise for both runs, so that only
the conditioning changes:

```python
import h5py, numpy as np, torch               # plus the imports and h5 of the section 1 example

model = load_model(ckpt_path, num_integration_steps=50)   # fewer Euler steps: faster
norm = compute_norm_stats(h5)
dataset = GenericNeighborsDataset(h5, norm=norm)
a = dataset.survey_names[0]

target, samegal, sameins, meta = dataset[0]   # even position: target instrument A, samegal = B view
with h5py.File(h5) as f:                      # 5 instrument-A stamps from another field
    field, has_a = f["field"][:], f["has_a"][:].astype(bool)
    other_field = 7                           # any field id other than field[meta["row"]]
    rows = np.flatnonzero(has_a & (field == other_field))[:5]
    other = torch.from_numpy(f["images_a"][rows])
mean, std = norm[a]
other = ((other - mean) / std)[None]          # (1, k, C, H, W), normalised like training

noise = torch.randn(1, model.in_channels, model.image_size, model.image_size)
as_observed = model.sample(samegal[None], sameins[None], torch.ones(1, len(sameins), dtype=torch.bool), x_noise=noise)
reobserved = model.sample(samegal[None], other, torch.ones(1, other.shape[1], dtype=torch.bool), x_noise=noise)
reobserved_flux = reobserved * std + mean     # back to the units stored in the file
```

- Shapes: `cond_image_samegal` is `(B, C, H, W)`, `cond_image_sameins` is `(B, k, C, H, W)`, and
  `masks` is `(B, k)` bool (True = real neighbour; if omitted, every slot counts as real). Use
  about as many neighbours as in training (`max_neighbors`, 5 in the paper config).
- Each Euler step runs both encoders on all inputs plus the UNet, so the cost grows with
  `num_steps` (default `num_integration_steps`, 250 in the paper config) and with `k`.
- Draw several noise samples to see the spread. `galaxy_counter.viz` has `to_rgb`, `show_row` and
  `moment_radius` (flux-weighted RMS radius, pixels) to view and measure the outputs.
- For HSC x Legacy, preprocess the neighbour stamps with `preprocess_raw_image`. To return to
  flux, un-normalise with `NORM_DICT["hsc"]` or `NORM_DICT["legacy_zoom"]`, then apply
  `galaxy_counter.data.preprocessing.RangeCompress().backward(x)`. The result is on the Legacy
  flux scale (nanomaggies) for both surveys; the clamp is not undone.
- `notebooks/01_quickstart.ipynb` runs this recipe on the toy survey;
  `notebooks/04_pretrained_hsc_legacy.ipynb` uses the paper checkpoint on real stamps.

## 6. Pitfalls

- **Normalise inputs exactly as in training.** For generic data with `data.norm: auto`,
  `compute_norm_stats(h5)` with default arguments gives the same numbers (fixed seed, 2,000 rows),
  and the run's `config.yaml` records them under `data.norm`.
  For HSC x Legacy, use `preprocess_raw_image` (48 px crop, clamp, zeropoint rescaling, arcsinh,
  Legacy zoom, `NORM_DICT`) and keep the first 4 bands. Unnormalised inputs still give
  embeddings without any error, but those embeddings are meaningless.
- **Pooling and sizes.** `flat` keeps token position (`S * D` features); `mean` discards it
  (`D`). The development pipeline and retrieval always use flat, so compare models at the same
  pooling. Sizes depend on `image_size` and `cross_attention_dim` (section 1). The `hsc_legacy_*`
  keys are twice as wide, and contrastive embeddings are 256-d.
- **Untrained baseline.** Always report it. `prepare_embeddings` builds it from the checkpoint's
  hyperparameters under `torch.manual_seed(--seed)`. In your own code, use
  `ConditionalFlowMatchingModule(**model.hparams)` under a fixed seed (add `lambda_geometric=0.0`
  if the checkpoint was trained with the geometric loss and geomloss is not installed). This
  also copies `encoder_zero_init_last`. With the default (`True`), an untrained encoder is close
  to a sparse sampler of input pixels ([architecture.md](architecture.md)), so the baseline must
  use the trained model's setting.
- **Probe noise.** `train_probes` reports R² on the split it also uses for early stopping, and
  `r2_probe` uses one random split. Repeat with several seeds before you read small differences.
- **Row alignment.** `embed_generic_dataset(...)["rows"]` holds file rows; `dataset.labels()` is in anchor order.
