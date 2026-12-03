# Changelog

## 0.2.0 (December 2026): a usable public release

The repository was reorganised into a tidy package, made configurable, documented for
people and for coding agents, and given tests and notebooks. The model maths is
unchanged: with the same arguments, the new model class produces the same initial
weights, losses and samples as the old one (checked when the code moved). Several
defaults changed for new runs; see "Behaviour changes" below.

### Layout

| Old path | New path |
|---|---|
| `src/galaxy_counter/neighbors.py` | `src/galaxy_counter/data/neighbors.py` |
| `src/galaxy_counter/data.py` | `data/paired.py`, `data/transforms.py`, `data/normalization.py` (the triplet/lens/mask datasets used only by research scripts moved to `experiments/legacy_datasets.py`) |
| `preprocessing/image_preprocessing.py` | `data/preprocessing.py` |
| `models/double_train_fm_neighbors.py` | `models/flow_matching.py` (the old module name still works as an alias) |
| `train/neighbours_train.py` | `training/train.py` (now a config-driven CLI) |
| `downstream/prepare_all.py` | `downstream/prepare_embeddings.py` |
| `downstream/predict_all.py` | `downstream/train_probes.py` |
| `downstream/predict_baseline.py` | `downstream/train_probes_pixel_baseline.py` |
| `downstream/makeplot_v2.py` | `downstream/plot_r2.py` |
| `neighbor_search/make_latents_all.py`, `search_neighbors.py`, `neighbors_plot.py` | `retrieval/build_latents.py`, `retrieval/search.py`, `retrieval/plot_query.py` |
| `baseline/...` | `baselines/contrastive/...` |
| `scripts/save_neighbor_shards.py`, `merge_neighbor_shards.py` | `data/shards_save.py`, `data/shards_merge.py` (command-line tools) |
| `new_dataset_guide.md` | `docs/adapting_to_new_data.md` |

Output CSV and H5 file names of the evaluation pipeline are unchanged
(`predict_all_<suffix>.csv`, `downstream_*_<suffix>.h5`).

### New

- **Paths in one place** (`galaxy_counter.paths`): every data file has a key, set with an
  environment variable `GALAXY_COUNTER_<KEY>` or in `configs/paths.yaml`;
  `python -m galaxy_counter.paths` shows what is in effect. No hard-coded cluster paths
  remain in the package. Outputs default to `./outputs/`.
- **Training CLI** (`python -m galaxy_counter.training.train --config ...`): YAML configs with
  `--set key=value` overrides and `--dry-run`; unknown keys are errors; `trainer.enable_progress_bar`; data modes
  `precomputed`, `neighbors`, `neighbors_ram`, `generic`; W&B, CSV or no logging;
  `run.resume_from`; one run directory per run (also under multi-GPU `srun`), with the
  resolved `config.yaml`, checkpoints and figures. Configs: `configs/train_paper.yaml`,
  `configs/train_toy.yaml`. SLURM template: `scripts/slurm_train.sbatch`.
- **Any two instruments**: `data/generic.py` (a simple HDF5 layout, `GenericNeighborsDataset`,
  `save_generic_h5` (with file attributes), `check_generic_h5` / `python -m galaxy_counter.data.generic --check`,
  `compute_norm_stats`), `data/neighbor_index.py` (neighbours from sky positions or from a
  grouping such as exposure or tile), and the model's `survey_names` option.
- **Toy surveys** (`data/synthetic.py`, `python -m galaxy_counter.data.synthetic`): objects with
  known physics, observed under known per-field PSF and noise, in the generic layout or as a
  miniature of the HSC x Legacy file.
- **Evaluation for any data**: `downstream/embed.py` (load a checkpoint, physics and instrument
  embeddings), `downstream/probe.py` (R² probes and tables), `downstream/umap_latents.py`
  (the paper's latent-space UMAP figure with the pair distance ratio, as a CLI and an API; colours by
  one value per object or one per view).
- **Paper checkpoints load**: `models.flow_matching.load_checkpoint` loads checkpoints trained
  with the authors' research code (they carry extra hyperparameters the class did not accept);
  `prepare_embeddings`, `retrieval.build_latents` and `downstream.embed.load_model` use it.
- `downstream/prepare_pixel_baseline.py`: the per-channel mean/std features read by
  `train_probes_pixel_baseline` (the producer was missing).
- Model options: `lr_schedule`, `figures_dir`, `encoder_zero_init_last`; the model's forward pass is split
  into `encode_conditioning` and `velocity`, and `sample()` encodes the conditioning once instead of at
  every Euler step (the same result in eval mode, much faster with many steps).
- `galaxy_counter.viz`: small plotting helpers.
- `CITATION.cff` (arXiv:2604.09787).
- Documentation: README, `docs/` (architecture, data formats, training, evaluation,
  adapting to new data, codebase tour), `AGENTS.md` and `docs/agent_recipes/` for coding
  agents, `experiments/README.md`.
- Notebooks: `01_quickstart`, `02_architecture_tour`, `03_bring_your_own_data`,
  `04_pretrained_hsc_legacy`.
- Tests (`pytest`, CPU, a few minutes) on toy data.

### Behaviour changes

- **Learning-rate schedule defaults to `cosine`** (annealed over the run, per step). The
  published runs used what is now `lr_schedule: paper`: `CosineAnnealingLR(T_max=max_epochs)`,
  which under step-based training alternates the learning rate between `lr` and 0 at every
  epoch boundary. Set `lr_schedule: paper` to reproduce them exactly.
- **`lambda_geometric` defaults to 0** in the model constructor (it was 0.3, which silently
  enabled the Sinkhorn loss and required `geomloss` whenever the model was built in Python).
  The paper and the training CLI use 0.
- Periodic checkpoints are named `latest-step=<N>.ckpt` (was `latest-step=step=<N>.ckpt`).
- The untrained baseline in `prepare_embeddings` now has the checkpoint's own architecture
  and is seeded with `--seed` (it was always the 48 px paper model, unseeded).
- `train_probes` writes `r2_random` / `mae_random` columns.
- wandb, umap-learn, geomloss and scienceplots are optional imports.

### Fixes

- `train_probes` and `train_probes_pixel_baseline` crashed before parsing arguments
  (`_here` and `Path` were undefined).
- The `random` probe variant read the untrained embeddings instead of the random ones.
- The old training script's raw-HDF5 mode dropped the neighbour masks, so padded neighbours
  were encoded as real ones.
- The AMD-only hipBLAS call raised on CUDA builds; it now runs only on ROCm.
- With `trainer.devices: -1` the step budget was divided by -1 and training stopped after
  one step.
- Validation figures crashed for images with fewer than 3 channels.
- `retrieval.search --index` help text, `plot_query` column description, and a 3-channel
  placeholder for empty Legacy neighbour lists.
- A training run that failed after choosing its run directory could leave its stamp in the
  environment for the next run in the same process; processes launched by Lightning now
  recognise they are not rank 0.
- `check_generic_h5` reports image sizes that are not divisible by 8.
- Documented (not changed): the Legacy zoom crops 31 of 48 pixels, so the zoomed view is offset by
  half a pixel; the published models were trained this way.

### Compatibility notes

- Imports changed (see the table). `from galaxy_counter.models.double_train_fm_neighbors
  import ConditionalFlowMatchingModule` and `--module double_train_fm_neighbors.py` still work.
- Checkpoints trained before this release load with `load_checkpoint` (or
  `ConditionalFlowMatchingModule.load_from_checkpoint` for checkpoints from this package).
- The evaluation pipeline in `downstream/` is the authors' development pipeline; the paper's
  final table came from a later, unified evaluation that is not part of this repository.
