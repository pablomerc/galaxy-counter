# Recipe: a new instrument pair, end to end

**Goal.** Train the model on two instruments of your own and check, with probes, that the
physics latent holds object properties and the instrument latent holds observing conditions.
No change to `src/` is needed: you write one HDF5 file in the generic layout and one config.

**Inputs needed.**
- Images of objects seen by both instruments (the training anchors), centred on the object.
  Objects seen by only one instrument are welcome: they serve as neighbours.
- What "same observing conditions" means for your data: sky positions (`ra`, `dec` in degrees)
  or a group id (exposure, night, detector, tile).
- Optional numeric labels for probes: physical properties and observing conditions.
- A GPU for real runs; a CPU is enough for the smoke test.

## Steps

1. **Choose the common format.** Both instruments must give `(C, H, H)` arrays with the same
   `C` and `H`. `H` must be divisible by 8; 32 to 48 px is the tested range (48 px gives 4
   tokens per image, 32 px gives 1). Any channel count works
   (see [change_image_size_or_bands.md](change_image_size_or_bands.md)).
2. **Preprocess each instrument** into `float32` arrays `images_a`, `images_b` of shape
   `(N, C, H, H)`, one row per object: centre crop, resample both to the same field of view
   (the HSC x Legacy pipeline zooms Legacy for this), select or pad bands, compress the
   dynamic range, replace NaN/inf by 0, and leave zeros where a view is missing. Do not skip
   the range compression: training only normalises with one `(mean, std)` per instrument, and
   with linear fluxes bright cores sit tens of standard deviations above the sky and make
   training unstable. Use an arcsinh stretch `s * arcsinh(x / s)` (linear below the softening
   `s`, logarithmic above): the toy writer uses `s = 0.1`, the HSC x Legacy pipeline
   `galaxy_counter.data.preprocessing.RangeCompress().forward` (`arcsinh(x/0.01)*0.01*10`).
3. **Build the neighbour indices** (rows with the same instrument and the same conditions):
   ```python
   from galaxy_counter.data.neighbor_index import sky_neighbors, group_neighbors
   nb_a, _ = sky_neighbors(ra, dec, 20, radius_deg=0.05, candidate_mask=has_a)  # (N, 20), -1 = padding
   nb_b, _ = sky_neighbors(ra, dec, 20, radius_deg=0.05, candidate_mask=has_b)
   # without sky positions: one id per object and instrument (exposure, night, tile, ...)
   # nb_a = group_neighbors(exposure_a, 20, candidate_mask=has_a)
   ```
   Pick a radius inside which PSF and depth barely change (the paper used 0.05 deg).
4. **Write the file** with `save_generic_h5` (it writes uncompressed image datasets, which
   suits training's random row reads):
   ```python
   from galaxy_counter.data.generic import save_generic_h5
   save_generic_h5("data/my_pairs.h5", images_a, images_b, nb_a, nb_b, has_a=has_a, has_b=has_b,
                   survey_names=("inst_a", "inst_b"),   # two different names, order = (A, B)
                   labels=labels)                       # {name: (N,) numeric array} = probe labels
   ```
   Writing the same datasets with plain `h5py` also works
   ([data_format.md](../data_format.md#3-generic-two-instrument-layout)).
5. **Check it.** Fix every `error` before going on:
   ```bash
   python -m galaxy_counter.data.generic --check data/my_pairs.h5
   ```
   It prints the `in_channels` and `image_size` to use and the number of training anchors.
6. **Write the config.** `cp configs/train_toy.yaml configs/train_mydata.yaml`, then set
   `run.name`; `data.mode: generic`, `data.path: data/my_pairs.h5`, `data.max_neighbors`
   (paper 5, at most your stored K); `model.in_channels` and `model.cond_channels` to `C`,
   `model.image_size` to `H`. For a paper-size model use `model_channels: 128`,
   `channel_mult: [1, 2, 4, 4]`, `layers_per_block: 2`, `cross_attention_dim: 16`,
   `lr: 1.0e-4` (the toy config already has `lr: 1.0e-4` and `lr_schedule: cosine`). The toy
   config also sets `encoder_zero_init_last: false` for its 32 px stamps; delete that line to
   use the paper default `true`, or keep it, and report which you used. Set
   `trainer.num_steps`, `devices`, `precision` (`bf16-mixed` on recent GPUs, `32-true` on CPUs)
   and `logger.kind` (`csv` needs nothing extra).
7. **Dry run and smoke train** (CPU is fine):
   ```bash
   python -m galaxy_counter.training.train --config configs/train_mydata.yaml --dry-run
   python -m galaxy_counter.training.train --config configs/train_mydata.yaml \
       --set run.name=mydata-smoke --set trainer.num_steps=20 --set trainer.val_check_interval=20 \
       --set trainer.checkpoint_every_n_steps=20 --set trainer.num_sanity_val_steps=1 \
       --set trainer.limit_val_batches=2 --set model.num_integration_steps=5 \
       --set trainer.precision=32-true --set trainer.accelerator=cpu --set trainer.devices=1
   ```
8. **Train for real** on a GPU, or on a cluster ([cluster_training.md](cluster_training.md)).
   The training log prints `[data] measured normalization: {...}`, and the run's `config.yaml`
   records the same values under `data.norm`. A job stopped by a time limit continues with
   `--set run.resume_from=<run dir>/checkpoints/latest-step=<N>.ckpt` and the same config.
9. **Probe both latents against an untrained twin:**
   ```python
   import torch
   from galaxy_counter.data.generic import GenericNeighborsDataset, compute_norm_stats
   from galaxy_counter.downstream.embed import load_model, embed_generic_dataset
   from galaxy_counter.downstream.probe import probe_table
   from galaxy_counter.models.flow_matching import ConditionalFlowMatchingModule

   h5 = "data/my_pairs.h5"
   ds = GenericNeighborsDataset(h5, norm=compute_norm_stats(h5))  # = training norm for norm: auto
   model = load_model("outputs/checkpoints/mydata/<timestamp>/checkpoints/latest-step=<N>.ckpt")
   torch.manual_seed(0)
   untrained = ConditionalFlowMatchingModule(**dict(model.hparams)).eval()
   a = ds.survey_names[0]
   for name, m in (("trained", model), ("untrained", untrained)):
       emb = embed_generic_dataset(m, ds, max_items=4000)          # first 4000 anchors
       labels = {k: v[: len(emb["rows"])] for k, v in ds.labels(["<physics_col>", "<condition_col>"]).items()}
       print(name, probe_table({"physics": emb[f"physics_{a}"], "instrument": emb[f"instrument_{a}"]},
                               labels, kind="ridge"), sep="\n")
   ```
   For the latent maps: `python -m galaxy_counter.downstream.umap_latents --checkpoint <ckpt>
   --data data/my_pairs.h5 --layout generic --color-by <column>` (needs `umap-learn`), or from
   Python `latent_umaps(embed_generic_dataset(model, ds, max_items=4000), ds.survey_names)`,
   then `plot_latent_umaps` (both in `galaxy_counter.downstream.umap_latents`).

## How to verify

- `--check` prints `OK`; the smoke run writes `checkpoints/latest-step=20.ckpt`.
- During training `val/loss` and `val/mse` go down; the sample grids in the run's `figures/`
  (or in W&B with `logger.kind: wandb`) show the target object with the target instrument's
  blur and noise.
- Probes: physical labels score higher from `physics` than from `instrument`, condition labels
  the reverse, and both beat the untrained twin. The UMAP pair distance ratio is well below 1
  for the physics latent.

## Common failure modes

| Symptom | Cause |
|---|---|
| `--check`: rows list themselves, or point to rows without that instrument's image | build each index with `candidate_mask=has_a` / `has_b`; `sky_neighbors` already drops self |
| `0 training anchors` | no rows with both views and a neighbour on each side: radius too small, or `has_*` wrong |
| shape error at the first step or validation | `in_channels`, `cond_channels` or `image_size` do not match the file |
| loss spikes or NaN, samples dominated by bright cores | images not range-compressed (step 2) |
| physics probes no better than untrained | too few steps, conditions not shared by neighbours, or normalisation mismatch ([debug_training.md](debug_training.md)) |
| probes look random | labels misaligned: `ds.labels()` is in anchor order; `emb["rows"]` holds file rows |
