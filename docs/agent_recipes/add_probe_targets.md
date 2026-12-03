# Recipe: add probe targets

**Goal.** Measure how well a new label (a physical property or an observing condition) can be
read off the physics and instrument latents. A probe is a small regressor trained on frozen
embeddings; its R² on held-out objects is the score.

**Inputs needed.** A trained checkpoint, the data it was trained on, and the new label as one
number per object.

## Generic data

1. **Add the column to the HDF5.** Any `(N,)` dataset with a numeric or bool dtype (except
   `has_a`, `has_b`) is a label; training ignores it, so you can add it after training:
   ```python
   import h5py
   with h5py.File("data/my_pairs.h5", "r+") as f:
       f.create_dataset("my_label", data=values.astype("float32"))  # shape (N,): one value per file row
   ```
   Strings are ignored: store categories as integer codes. NaN is fine; probes drop non-finite
   rows. Conditions differ between instruments, so store one column per instrument (the toy
   survey has `psf_a`, `psf_b`, `noise_a`, `noise_b`).
2. **Confirm it is seen:** `python -m galaxy_counter.data.generic --check data/my_pairs.h5`
   prints the number of usable label columns and the first 12 names; `ds.label_keys` lists
   all of them.
3. **Probe.** Use the same normalisation as training and an untrained twin as the baseline:
   ```python
   import torch
   from galaxy_counter.data.generic import GenericNeighborsDataset, compute_norm_stats
   from galaxy_counter.downstream.embed import load_model, embed_generic_dataset
   from galaxy_counter.downstream.probe import probe_table
   from galaxy_counter.models.flow_matching import ConditionalFlowMatchingModule

   h5 = "data/my_pairs.h5"
   ds = GenericNeighborsDataset(h5, norm=compute_norm_stats(h5))
   model = load_model("<run>/checkpoints/latest-step=<N>.ckpt")
   torch.manual_seed(0)
   twin = ConditionalFlowMatchingModule(**dict(model.hparams)).eval()
   a, b = ds.survey_names
   for tag, m in (("trained", model), ("untrained", twin)):
       emb = embed_generic_dataset(m, ds, max_items=4000)
       labels = {k: v[: len(emb["rows"])] for k, v in ds.labels(["my_label", "psf_a"]).items()}
       feats = {k: emb[k] for k in (f"physics_{a}", f"physics_{b}", f"instrument_{a}")}
       print(tag, probe_table(feats, labels, kind="mlp"), sep="\n")
   ```
   `ds.labels(keys)` returns the anchors' values in dataset order, and
   `embed_generic_dataset(..., max_items=n)` embeds the first `n` anchors, so slicing `[:n]`
   aligns them. `emb["rows"]` holds file rows, not positions.
4. **Read the table** (labels x embeddings): a physical label should score high from both
   `physics_*` columns; a condition of instrument A should score high from `instrument_<a>`
   and low from `physics_*`. Compare every number with the untrained row. `kind="ridge"` is a
   fast linear probe; `kind="mlp"` (one hidden layer of 128, early stopping) is closer to the
   paper's probe. Each call uses one random 90/10 split: repeat with several `seed` values
   before you trust small differences.

## HSC x Legacy development pipeline

`downstream/prepare_embeddings.py` writes three files per checkpoint and `--suffix`;
`downstream/train_probes.py` reads them and trains an MLP (256, 128) per task on a 90/10 split.
Where each label comes from:

| File (`outputs/downstream/`) | Labels stored at prepare time | Target lists in `prepare_embeddings.py` |
|---|---|---|
| `downstream_mmu_<suffix>.h5` | names in `METADATA_PARAMS_MMU` found in the `mmu_metadata_h5` file | `physics_mmu`, `instrument_mmu_legacy`, `instrument_mmu_hsc` |
| `downstream_legacy_provabgs_<suffix>.h5` | every 1-D column of the PROVABGS FITS files except `FITS_DROP_COLS` | `physics_provabgs` |
| `downstream_neighbors_<suffix>.h5` | every numeric non-image column of the neighbours HDF5 | `instrument_neighbors_legacy`, `instrument_neighbors_hsc`, `instrument_neighbors_hsc_psf_fwhm` |

Steps:

1. Add the column name to the right target list in `prepare_embeddings.py`. `TASKS` in
   `train_probes.py` reads these lists: `(task name, file stem, encoder for the untrained and
   random baselines (1 physics, 2 instrument), targets)`. For a new group, add a `TASKS` entry with
   stem `mmu`, `legacy_provabgs` or `neighbors`.
2. For an MMU label, also add it to `METADATA_PARAMS_MMU` and re-run `prepare_embeddings`
   (labels are saved when the file is written). Neighbours and PROVABGS columns are already
   stored if they exist in the source file.
3. A derived label (computed from stored columns) goes in `load_h5_variants` in
   `train_probes.py`; `hsc_<band>_psf_fwhm` from the PSF moments is the example.
4. Run:
   ```bash
   python -m galaxy_counter.downstream.prepare_embeddings --checkpoint <ckpt> --suffix <run>   # all three files
   #   add --datasets mmu to rewrite only the MMU file when the other two already exist
   python -m galaxy_counter.downstream.train_probes --suffix <run>
   python -m galaxy_counter.downstream.plot_r2 --suffix <run>
   ```
   `prepare_embeddings` needs a GPU for speed; it does not need geomloss (its untrained twin
   sets `lambda_geometric=0`) unless the checkpoint itself was trained with the geometric loss.
   `train_probes` needs all three files present.
5. Plot labels: `plot_r2.py` averages per-band targets with `AVERAGE_PATTERNS`, renames them
   with `LABEL_MAPPING`, drops `DEC`, and groups names starting with `hsc_` as HSC, `legacy_`
   or `EBV` as Legacy, everything else as Physics. Add a pattern for a new multi-band label.
6. The contrastive baseline keeps its own copies of the lists in
   `baselines/contrastive/train_probes.py`; edit them too if you compare against it.

This is the development pipeline, not the 5,469-galaxy evaluation behind the paper table.

## How to verify

- Generic: the new column is in `ds.label_keys`, and its probe row has finite values for both models.
- HSC x Legacy: `train_probes` prints `<target>: R2 physics=... instrument=... untrained=... mean=...`
  and `outputs/downstream/predict_all_<run>.csv` has a row per target with columns `r2_physics`,
  `r2_instrument`, `r2_untrained`, `r2_random`, `r2_mean` and the matching `mae_*`. `r2_random`
  (a probe on N(0, 1) embeddings) should be near or below 0.

## Common failure modes

| Symptom | Cause |
|---|---|
| label missing from `ds.label_keys` / `ds.labels()` | not shape `(N,)`, a string dtype, or named `has_a`/`has_b` |
| `KeyError` in `ds.labels` | typo; `ds.label_keys` lists valid names |
| `Warning <task>: targets not in H5 (skipped)` | the column was not stored at prepare time (MMU) or does not exist in the source file |
| a task loses many rows | rows with any non-finite target of that task are dropped for all its targets |
| probe R² near 0 everywhere | labels misaligned with embeddings, or unnormalised inputs |
