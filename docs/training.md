# Training

How to train the model with
[`src/galaxy_counter/training/train.py`](../src/galaxy_counter/training/train.py): config
system, data modes, multi-GPU runs, checkpoints, logging, SLURM. The model is described in
[architecture.md](architecture.md), file formats in [data_format.md](data_format.md).
Install the package first ([README](../README.md#install)) and run all commands from the
repository root: the configs use relative paths. [Notebook 01](../notebooks/01_quickstart.ipynb)
trains on the toy survey (on a GPU, or a shorter smoke test on a CPU) and looks at the results.

```bash
# toy survey on a CPU: make the data, then train 300 steps (a smoke test, several minutes on 4 cores)
python -m galaxy_counter.data.synthetic --out outputs/toy/toy_survey.h5
python -m galaxy_counter.training.train --config configs/train_toy.yaml

# the paper configuration (4 GPUs, pre-baked batches; see "Pre-baking shards" below),
# with overrides; --dry-run only prints the resolved config
python -m galaxy_counter.training.train --config configs/train_paper.yaml \
    --set trainer.devices=1 --set trainer.num_steps=5000 --set logger.kind=csv --dry-run
```

`scripts/run_neighbors_train.sh` wraps the same command: it uses `$CONFIG` (default
`configs/train_paper.yaml`) and passes extra arguments through.

## The config system

A config has five sections: `run`, `data`, `model`, `trainer` and `logger`. The
resolved config is built in three layers; later layers win:

1. `DEFAULTS` in `train.py` (every key exists here);
2. the YAML file given with `--config`;
3. each `--set key=value`, applied in command-line order (a later `--set` of the same
   key wins).

**Unknown keys are errors.** A key that is not in `DEFAULTS` stops the run with
`KeyError: unknown config key 'model.lr_shedule'. Known keys: [...]`, so a typo
cannot fall back to a default silently. In the YAML file, a section given a non-mapping
value raises `TypeError`. Values are not type-checked (see the `1e-4` row below).

**`--set` values are parsed as YAML** (`yaml.safe_load`):

| You write | The config gets |
|---|---|
| `--set trainer.devices=2` | the integer `2` |
| `--set model.lr=3.0e-4` | the float `0.0003` |
| `--set model.lr=1e-4` | the **string** `"1e-4"` (PyYAML needs a decimal point: write `1.0e-4`) |
| `--set 'model.channel_mult=[1,2,2,2]'` | a list (quote it for the shell) |
| `--set data.norm=null` | `None` (`~` also works) |
| `--set logger.kind=none` | the string `"none"` (that is the intended value here) |

**`--dry-run`** prints the resolved config and exits without importing Lightning or
reading data. Use it to check overrides.

**`config.yaml`.** Every run writes the resolved config to `<run_dir>/config.yaml`
(see [Outputs](#validation-checkpoints-and-outputs)), with `model.figures_dir` filled in and,
for `data.norm: auto` in `generic` mode, the measured `{name: [mean, std]}` in place of `auto`.
`run.checkpoint_dir: null` stays `null`. With several GPUs only rank 0 writes it.

`configs/train_paper.yaml` restates the defaults and only changes `run.name`. The "Toy"
columns give what `configs/train_toy.yaml` sets; an empty cell means the default.

### `run`

| Key | Default | Toy | Meaning |
|---|---|---|---|
| `name` | `neighbours-48x48-zdim16` | `toy` | Run name; a sub-directory of `checkpoint_dir`; the W&B run name. The paper config uses `neighbours-48x48-zdim16-geom0.0`. |
| `seed` | `42` | `0` | `pl.seed_everything(seed, workers=True)`: weight init, the train/val split, noise and `t` draws, `random_neighbors`. |
| `checkpoint_dir` | `null` | | Parent of the run directory. `null` = the paths key `checkpoint_dir` (default `./outputs/checkpoints`). |
| `resume_from` | `null` | | A checkpoint to continue from: weights, optimiser, step count and LR schedule are restored; the run gets a new run directory ([Resuming a run](#resuming-a-run)). |

### `data`

| Key | Default | Toy | Meaning |
|---|---|---|---|
| `mode` | `precomputed` | `generic` | Dataset class: `precomputed`, `neighbors`, `neighbors_ram` or `generic` ([Data modes](#data-modes)). |
| `path` | `null` | `outputs/toy/toy_survey.h5` | File to read. `null` = paths key `precomputed_h5` (mode `precomputed`) or `neighbors_h5` (other modes). |
| `max_neighbors` | `5` | `5` | Neighbour slots `k` per anchor. Used by `neighbors`, `neighbors_ram`, `generic`; baked into the shards for `precomputed`. |
| `crop_size` | `48` | | Centre crop of the raw 160x160 stamps. `neighbors` and `neighbors_ram` only. |
| `random_neighbors` | `false` | | `generic` only: random same-instrument rows instead of the stored neighbours ([ablation](#random-neighbours-ablation)). |
| `norm` | `auto` | `auto` | `generic` only. `auto` measures per-instrument (mean, std) on up to 2,000 images each, prints them and records them in the run's `config.yaml`; a mapping `{name_a: [mean, std], name_b: [mean, std]}` uses fixed values; `null` leaves images as stored. |
| `val_ratio` | `0.05` | `0.1` | Fraction held out for validation (`random_split`, seeded by `run.seed`). |
| `batch_size` | `64` | `16` | Batch size **per device**. |
| `num_workers` | `0` | | DataLoader workers. Keep 0 for `precomputed`; use several for `neighbors` and large `generic` files. |

### `model`

These are keyword arguments of `ConditionalFlowMatchingModule`
([architecture.md](architecture.md#constructor-arguments) explains each one).

| Key | Default | Toy | Meaning |
|---|---|---|---|
| `in_channels` | `4` | `3` | Channels of the target image (UNet input and output). |
| `cond_channels` | `4` | `3` | Input channels of both encoders. In practice equal to `in_channels`. |
| `image_size` | `48` | `32` | Image side in pixels. Must equal the data and be divisible by 8. |
| `model_channels` | `128` | `32` | Base UNet width. Multiple of 32. |
| `channel_mult` | `[1, 2, 4, 4]` | `[1, 2, 2, 2]` | Width multiplier per UNet level. Exactly 4 entries. |
| `layers_per_block` | `2` | `1` | Layers per UNet block. |
| `attention_head_dim` | `8` | | Passed to diffusers. |
| `cross_attention_dim` | `16` | `16` | Token width of both encoders and of the UNet cross-attention. |
| `pretrained_encoder` | `false` | | ImageNet weights for the two ResNet-18 encoders (the first conv is re-initialised when `cond_channels` is not 3). |
| `encoder_zero_init_last` | `true` | `false` | timm's `zero_init_last` for both encoders. `true` (paper) starts every residual branch at zero; `false` starts them active ([architecture.md](architecture.md#encoder-initialisation-zero_init_last)). |
| `lr` | `1.0e-4` | `1.0e-4` | AdamW learning rate. 3e-4 diverged on the toy survey in our tests. |
| `lr_schedule` | `cosine` | `cosine` | `cosine`, `linear`, `constant` or `paper` ([LR schedule](#learning-rate-schedule)). |
| `num_sample_images` | `10` | `4` | Validation examples cached for the sample grid (at most 6 are drawn). |
| `num_mse_images` | `32` | `16` | Validation examples sampled for `val/mse`. |
| `num_integration_steps` | `250` | `20` | Euler steps per sample during validation. |
| `lambda_generative` | `1.0` | | Weight of the flow-matching loss. |
| `lambda_geometric` | `0.0` | | Weight of the Sinkhorn loss; above 0 needs the `geometric` extra (`geomloss`). |
| `num_umap_batches` | `8` | `0` | Validation batches collected for the UMAP figure; 0 disables it. Needs the `viz` extra. |
| `mask_center` | `false` | | Compute the loss on the central `min(48, image_size)` square only. |
| `survey_names` | `null` | | `null` = the dataset's names (`hsc`/`legacy`, or the generic file's `survey_names` attribute). |
| `figures_dir` | `null` | | `null` = `<run_dir>/figures`. |

Every constructor argument except `concat_conditioning` (which must stay `False`) is in
this table. A new constructor argument can be set from a config only after it is added to
`DEFAULTS["model"]`.

For reference, the published HSC x Legacy checkpoint is the best (lowest `val/loss`) checkpoint of
its run, reached at step 87,000 (epoch 228); the config's nominal budget is 375,000 steps per GPU.

### `trainer`

| Key | Default | Toy | Meaning |
|---|---|---|---|
| `num_steps` | `1500000` | `300` | Total step budget ([Steps](#steps-devices-and-batch-size)). |
| `scale_steps_by_devices` | `true` | `false` | Divide `num_steps` by the number of devices to get `max_steps`. |
| `accelerator` | `auto` | | Lightning accelerator (`auto`, `gpu`, `cpu`). |
| `devices` | `4` | `1` | A positive integer, a list of GPU indices, or `-1` / `auto` for all visible GPUs. |
| `precision` | `bf16-mixed` | `32-true` | Lightning precision. Use `32-true` on CPUs. |
| `val_check_interval` | `1000` | `100` | Validate every N training steps (counted across epochs). |
| `limit_val_batches` | `1.0` | `4` | Fraction (float) or number (int) of validation batches per validation. |
| `log_every_n_steps` | `10` | `10` | Logging cadence of training metrics. |
| `checkpoint_every_n_steps` | `1000` | `100` | Cadence of the `latest` checkpoint. |
| `num_sanity_val_steps` | `0` | | Validation batches run before training starts. |
| `gradient_clip_val` | `null` | | Gradient clipping; `null` = none. |
| `enable_progress_bar` | `true` | | Lightning's progress bar; set `false` in notebooks and batch logs. |

### `logger`

| Key | Default | Toy | Meaning |
|---|---|---|---|
| `kind` | `wandb` | `csv` | `wandb`, `csv` or `none` ([Loggers](#loggers)). |
| `project` | `galaxy-flow-matching-neighbours` | | W&B project name. |

## Data modes

| `data.mode` | Reads | Preprocessing | RAM per process | Use for |
|---|---|---|---|---|
| `precomputed` | pre-baked shards or the train VDS | done at bake time | the whole file | paper-scale training; fastest |
| `neighbors` | raw HSC x Legacy neighbours HDF5 | on the fly, per sample | small | short runs, debugging, before baking |
| `neighbors_ram` | the same file, image arrays loaded into RAM | on the fly | about 430 GB for the full file | machines with that much memory |
| `generic` | any two instruments, generic layout | normalisation only | small | your own data, the toy survey |

- **`neighbors` / `neighbors_ram`.** Anchors are the cross-matched rows
  (`source_type == 0`) that have at least one valid neighbour in each survey. Even
  dataset indices use HSC as the target and odd ones Legacy. Each image is centre-cropped
  to `crop_size`, clamped per band, range-compressed and normalised; HSC is first put on
  the Legacy flux scale and loses its y band, Legacy is zoomed to the HSC field of view.
  Neighbours are the first `max_neighbors` valid entries of the stored index. `neighbors`
  reads up to `2 + max_neighbors` stamps per sample from disk at random positions, so it is
  I/O bound; raise `num_workers`. `neighbors_ram` first loads `images_hsc` and
  `images_legacy` completely (468,197 x (5 + 4) x 160 x 160 float32, about 430 GB).
- **`precomputed`.** Pre-baking changes speed, not content: the shards hold exactly the
  samples `neighbors` would produce. `max_neighbors` and the crop are fixed when the shards
  are written; `data.max_neighbors` and `data.crop_size` are ignored. The survey names come
  from the shards' `meta_survey`.
- **`generic`.** The layout of `galaxy_counter.data.generic`
  ([data_format.md](data_format.md#3-generic-two-instrument-layout)). Images must already
  be preprocessed, including a range compression such as arcsinh (without it, bright cores
  dominate after normalisation and training is unstable); the dataset only applies `data.norm`. Check a file with
  `python -m galaxy_counter.data.generic --check FILE`. For your own instruments start
  from [adapting_to_new_data.md](adapting_to_new_data.md).

In every mode the validation split is taken from the one file the mode reads
(`data.val_ratio`); it depends on `run.seed` and the dataset length.

## Pre-baking shards

Random reads from the roughly 600 GB neighbours file are slow. `shards_save` reads it
once with several workers and writes preprocessed, padded batches to compressed HDF5
shards; `shards_merge` links them into HDF5 virtual datasets (VDS) without copying.

```bash
# 1. bake (reads the paths key 'neighbors_h5' unless --source is given)
python -m galaxy_counter.data.shards_save --out-dir /path/to/neighbor_batches \
    --max-neighbors 5 --num-workers 8
# 2. merge: writes train_neighbors.vds (all shards but the last) and val_neighbors.vds (the last)
python -m galaxy_counter.data.shards_merge --in-dir /path/to/neighbor_batches --out-dir /path/to
# 3. point precomputed_h5 at the train VDS and train
export GALAXY_COUNTER_PRECOMPUTED_H5=/path/to/train_neighbors.vds
python -m galaxy_counter.training.train --config configs/train_paper.yaml
```

| `shards_save` flag | Default | Meaning |
|---|---|---|
| `--source` | paths key `neighbors_h5` | Input HDF5. |
| `--out-dir` | required | Directory for `neighbors_shard_0000.h5`, `..._0001.h5`, ... |
| `--mode` | `neighbors` | `neighbors` (HSC x Legacy file) or `generic` (generic layout). |
| `--max-neighbors` | `5` | Neighbour slots per sample (paper: 5). |
| `--batch-size` | `64` | Batch size while reading (training re-batches freely). |
| `--num-workers` | `8` | DataLoader workers; more workers = faster random reads. |
| `--chunks-per-file` | `50` | Batches per shard. |
| `--norm` | `auto` | `generic` mode: `auto` or `none`. |

The crop is the `NeighborsDataset` default of 48 px (no flag). If the bake crashes, the
buffered batches are saved as `neighbors_shard_XXXX_recovery.h5`, which `shards_merge`
skips. The VDS stores absolute shard paths, so do not move the shards after merging.
Training makes its own validation split from the train VDS; `val_neighbors.vds` is only
for separate evaluations, and a single shard `.h5` also works as `precomputed_h5`. Shard
contents: [data_format.md](data_format.md#2-pre-baked-shards-and-the-trainval-vds).

## Steps, devices and batch size

Training is step-based. The CLI sets Lightning's `max_steps` to `num_steps / n_devices`
when `scale_steps_by_devices` is true (default) and to `num_steps` otherwise. `n_devices`
is `devices` when it is an integer, its length when it is a list, the number of visible GPUs
(`torch.cuda.device_count()`) for `-1` or `auto` when CUDA is available and the accelerator is
`auto`, `gpu` or `cuda`, and 1 otherwise. On a CPU use `devices: 1`.
`max_steps` counts optimizer steps of each process. Each process draws its own batch of
`batch_size`, so the global batch is `batch_size x n_devices`; with scaling on, the total
number of training samples stays `num_steps x batch_size` whatever the GPU count.
The paper config gives 1,500,000 / 4 = 375,000 steps at a global batch of 256.

## Multi-GPU and precision

With more than one device the CLI uses Lightning DDP with
`strategy="ddp_find_unused_parameters_true"`; with one device, `"auto"`. Every process
builds its own dataset, so a `precomputed` file is loaded into RAM once per GPU. Logged
metrics are averaged across processes (`sync_dist=True`). `precision` is passed to
Lightning unchanged: the paper config uses `bf16-mixed`, the toy config `32-true`.

## Validation, checkpoints and outputs

Validation runs every `val_check_interval` training steps on `limit_val_batches` of the
validation split. It logs the losses and then draws samples for the figures and for
`val/mse`. Each sample costs `num_integration_steps` passes through the model, so
validation is much slower than a training step; lower `num_integration_steps` or
`num_mse_images`, or set `num_umap_batches: 0`, to make it cheaper.

| Metric | What it is |
|---|---|
| `val/loss` | The training objective on validation data: `lambda_generative x` flow-matching MSE `+ lambda_geometric x` Sinkhorn loss. Random `t` and noise, so it is noisy. |
| `val/loss_generative_<name>` | The flow-matching loss for anchors of one instrument. |
| `val/mse`, `val/mse_32` | Reconstruction error: one sample per cached example, compared with the true target over the central `min(48, image_size)` / `min(32, image_size)` square. |
| `val/mse_<name>` | `val/mse` for one instrument. |

The run directory is `<checkpoint_dir>/<run.name>/<stamp>/`, one per run. `<stamp>` is the
start time `YYYY-MM-DD_HHMMSS` (with `_1`, `_2`, ... appended if that directory exists), or
`job<SLURM_JOB_ID>.<SLURM_STEP_ID>` when `srun` starts one task per GPU (as in
`scripts/slurm_train.sbatch`). When one process starts the others itself (Lightning DDP on a
workstation), it passes its stamp to them, so every rank writes to the same directory:

```text
config.yaml                         resolved config
checkpoints/best-epoch=EE-step=N.ckpt   lowest val/loss so far (one kept)
checkpoints/latest-step=N.ckpt          every checkpoint_every_n_steps (one kept)
figures/                            validation sample grids and UMAP
logs/version_0/metrics.csv          logger.kind: csv
wandb/                              logger.kind: wandb
```

Load a checkpoint with `galaxy_counter.models.flow_matching.load_checkpoint(path)`. Keep
`val_check_interval` and `checkpoint_every_n_steps` at or below `max_steps`, or no
validation or `latest` checkpoint happens. Details of each file:
[data_format.md](data_format.md#9-training-run-directory).

### Resuming a run

`run.resume_from` continues a stopped run (a job that hit its time limit, a crash) from one
of its checkpoints. Lightning restores the weights, the optimiser state, the step count and
the learning-rate schedule, and training goes on until `max_steps`:

```bash
python -m galaxy_counter.training.train --config configs/train_paper.yaml \
    --set run.resume_from=outputs/checkpoints/<run.name>/<stamp>/checkpoints/latest-step=12000.ckpt
```

- The continuation writes to a **new** run directory (a new stamp); the old one is left as
  it was. Its `config.yaml` records `resume_from`.
- Use the **same config**: the same `run.seed` and data give the same train/validation
  split, and the model keys must match the checkpoint.
- Keep **`trainer.num_steps`** (and the device count) unchanged. The restored LR schedule
  keeps the run length of the original run: if you raise `num_steps` to train longer, the
  cosine is not stretched, and after the original end the learning rate climbs back up.
- `latest-step=N.ckpt` is the most recent state; `best-...ckpt` is the one with the lowest
  `val/loss`, possibly older.

## Loggers

| `logger.kind` | Metrics | Sample grids | UMAP |
|---|---|---|---|
| `wandb` | W&B project `logger.project`, run `run.name`, full config attached | logged to W&B (`val/sample_grid`, `val/sample_grid_row_scaled`) | saved to `figures/` and logged |
| `csv` | `<run_dir>/logs/version_0/metrics.csv` | saved to `figures/` | saved to `figures/` |
| `none` | not recorded | saved to `figures/` | saved to `figures/` |

`wandb` needs the `wandb` extra (`pip install -e ".[wandb]"`) and a W&B login. Without
`umap-learn` (the `viz` extra) the UMAP step prints an error and training continues.

## Learning-rate schedule

The optimiser is AdamW. `model.lr_schedule` picks the scheduler:

| Value | Scheduler | Effect |
|---|---|---|
| `cosine` (default) | `CosineAnnealingLR`, stepped every optimizer step over the run length | Smooth decay from `lr` to 0 over `max_steps`. |
| `linear` | `LinearLR` to 0, per step | Linear decay to 0 over `max_steps`. |
| `constant` | none | `lr` throughout. |
| `paper` | `CosineAnnealingLR(T_max=trainer.max_epochs)`, stepped per epoch | The schedule of the published runs (see below). |

**The `paper` quirk.** Training is step-based, so Lightning's `max_epochs` is -1 and the
scheduler gets `T_max = -1`. The learning rate then never anneals: it alternates between
`lr` and 0 at every epoch boundary, so about half of all optimizer steps apply no update.
The period is one epoch, so it depends on the dataset size and the number of GPUs (with the
paper data on 4 GPUs an epoch is at most about 385 steps).
`tests/test_model.py::test_lr_schedules` checks this behaviour.

Use `cosine` for new runs; both shipped configs do. Use `paper` only to reproduce the
published checkpoints exactly: add `--set model.lr_schedule=paper` to the paper command.

## SLURM

`scripts/slurm_train.sbatch` is a template for one node with 4 GPUs (4 tasks, 8 CPUs per
task, 200 GB memory, 24 h). Edit the `#SBATCH` lines for your cluster (partition, GPU
request, time) and uncomment the environment activation line. Submit from the repository
root; extra arguments go to the training CLI:

```bash
sbatch scripts/slurm_train.sbatch
sbatch scripts/slurm_train.sbatch --set run.name=my-run --set logger.kind=csv
CONFIG=configs/my_config.yaml sbatch scripts/slurm_train.sbatch
```

The script runs `srun python -m galaxy_counter.training.train --config "$CONFIG" --set
trainer.devices=4 "$@"`, so `srun` starts one process per SLURM task and Lightning uses each
as one DDP rank. All four write to one run directory, `job<SLURM_JOB_ID>.<step>`. To use
another number of GPUs, change `--ntasks-per-node` and `--gres` and pass the same number with
`--set trainer.devices=N` (your `--set` comes later and wins). If a job hits its time limit,
submit it again with `--set run.resume_from=<run dir>/checkpoints/latest-step=N.ckpt`
([Resuming a run](#resuming-a-run)); the new job gets its own run directory.

## AMD GPUs (ROCm)

On AMD MI210 GPUs hipBLASLt fails on some matrix shapes (`HIPBLAS_STATUS_INVALID_VALUE`).
Two guards avoid it. `train.py` calls `torch.backends.cuda.preferred_blas_library("hipblas")`
at import, only when `torch.version.hip` is set (ROCm builds; CUDA and CPU builds are
unaffected). The SLURM template exports `TORCH_BLAS_PREFER_HIPBLASLT=0`. Do both in your
own job scripts and code when you run the model on ROCm outside this CLI.

## Random neighbours ablation

With `data.mode: generic`, `data.random_neighbors: true` replaces each anchor's stored
neighbours with `max_neighbors` random rows that have a view from the same instrument
(never the anchor itself). The draw is fixed per anchor, seeded by `run.seed` and the
anchor index. The neighbours then share no observing conditions with the anchor, which
tests how much the instrument encoder depends on them. The key is ignored in the other
modes. Example: add `--set data.random_neighbors=true --set run.name=toy-random` to the
toy command.

## Resources

| Setting | What to expect |
|---|---|
| Toy config, 4 CPU cores | Several minutes for 300 steps; about 2 GB RAM. A smoke test: train longer (on a GPU) before you read probes. |
| Paper model | About 183M parameters. |
| `precomputed` RAM | `(2 + max_neighbors) x C x H x W x 4` bytes per sample: about 0.26 MB with the paper settings, so up to about 27 GB for the 103,741 cross-matched objects, **per GPU process**. The template asks for 200 GB for 4 processes. |
| `neighbors_ram` RAM | About 430 GB of raw images per process for the full file. |
| `neighbors` | Little RAM; speed limited by random HDF5 reads. |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ValueError: num_channels must be divisible by num_groups` | The UNet uses GroupNorm with 32 groups: make `model_channels` a multiple of 32. |
| `KeyError: unknown config key '...'` | A typo, or a key that `DEFAULTS` does not have. The message lists the known keys. |
| `KeyError: model keys not accepted by ConditionalFlowMatchingModule` | A key added to `DEFAULTS["model"]` that the constructor does not take. |
| `ValueError: --set expects key=value` | Write `--set section.key=value` with no spaces around `=`. |
| `FileNotFoundError: No path configured for 'precomputed_h5' ...` | Set `GALAXY_COUNTER_PRECOMPUTED_H5`, add the key to `configs/paths.yaml`, or set `data.path`. Same for `neighbors_h5`. `python -m galaxy_counter.paths` shows what is in effect. |
| `'precomputed_h5' points to ..., which does not exist` | The configured path is wrong. Relative paths are relative to the current directory. |
| `TypeError: '<=' not supported between instances of 'float' and 'str'` when training starts | `--set model.lr=1e-4` (or `1e-4` in the YAML file) is read as a string; write `1.0e-4`. |
| Shape error at the first step or first validation | `in_channels`, `cond_channels` or `image_size` do not match the data. Channel mismatches fail at the first step; an `image_size` mismatch only at the first validation, when samples are compared with the data. Set `--set trainer.num_sanity_val_steps=1` to run validation before training. |
| `Expected more than 1 value per channel when training` | At 32 px or less the encoder output is 1x1, and BatchNorm needs at least 2 images: use `batch_size >= 2`. |
| `val/loss` and `val/mse` disagree | They measure different things: `val/loss` is the noisy training objective (it picks the `best` checkpoint); `val/mse` compares full samples with the targets. Watch both. |
| `train/loss_generative_<name>` or `val/mse_<name>` is NaN | That batch had no anchor from that instrument (small batches). The total loss is not affected. |
| The learning rate rises again after a resumed run passes its original length | `trainer.num_steps` was raised on resume; the restored schedule keeps the original length. Resume with the original `num_steps`, or start a new run. |
| Loss spikes or NaN with images in linear flux units | Bright cores dominate after normalisation. Store range-compressed images (arcsinh), as the toy writer does. |
| `[UMAP] Error generating UMAP visualization` | Install the `viz` extra, or set `model.num_umap_batches: 0`. |
