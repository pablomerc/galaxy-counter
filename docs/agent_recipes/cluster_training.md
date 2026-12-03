# Recipe: train on a cluster

**Goal.** Train at full scale on a SLURM cluster with several GPUs on one node: pre-bake the
batches, size the job, submit it, and find the checkpoints.

**Inputs needed.** A config that passes the smoke train ([AGENTS.md](../../AGENTS.md#verify-after-every-change)),
the data file on a filesystem the compute nodes can read, the partition and GPU type, the
time limit, and the site's rules for login nodes.

## Steps

1. **Paths on the cluster.** Set the keys the job needs in `configs/paths.yaml` (copy of
   `configs/paths.example.yaml`) or as environment variables `GALAXY_COUNTER_<KEY>`, then check:
   ```bash
   python -m galaxy_counter.paths
   ```
   `checkpoint_dir` (default `./outputs/checkpoints`) should be on a filesystem with space.
2. **Pre-bake shards (recommended for large files).** Random reads from a big HDF5 limit the
   GPU. `shards_save` reads the data once and writes ready, padded, normalised batches;
   `shards_merge` joins them into virtual datasets. Run both as a CPU batch job, not on a login node:
   ```bash
   python -m galaxy_counter.data.shards_save --out-dir /path/to/shards --max-neighbors 5 --num-workers 8
   #   --source FILE (default: paths key neighbors_h5); --mode generic --norm auto for the generic layout
   python -m galaxy_counter.data.shards_merge --in-dir /path/to/shards --out-dir /path/to
   ```
   This writes `train_neighbors.vds` (all shards but the last) and `val_neighbors.vds` (the
   last). Train on the train VDS with `data.mode: precomputed` and `data.path` (or the paths
   key `precomputed_h5`); training makes its own validation split (`data.val_ratio`). The VDS
   stores absolute shard paths: do not move the shards afterwards. Normalisation,
   `max_neighbors` and anchor parity are fixed at bake time, and HSC x Legacy shards are 48 px.
3. **Size the job.** The `precomputed` mode loads the whole file into RAM in **every** GPU
   process: `(2 + max_neighbors) x C x H x H x 4` bytes per sample. Paper settings: about
   0.26 MB per sample, up to about 27 GB for the 103,741 cross-matched objects, per process.
   The template asks for 200 GB for 4 processes. Set `data.num_workers: 0` with shards.
4. **Write the job script.** Copy `scripts/slurm_train.sbatch` and edit the `#SBATCH` lines
   (partition, `--gres`, `--time`, `--mem`) and the environment activation line. It runs
   `srun python -m galaxy_counter.training.train --config "$CONFIG" --set trainer.devices=4 "$@"`
   from the submission directory, one task per GPU. For N GPUs, set `--ntasks-per-node=N`,
   `--gres=gpu:N`, and pass `--set trainer.devices=N` (later `--set` wins).
5. **Dry run, short job, then the real job:**
   ```bash
   python -m galaxy_counter.training.train --config configs/train_mydata.yaml --dry-run
   CONFIG=configs/train_mydata.yaml sbatch scripts/slurm_train.sbatch \
       --set run.name=mydata-short --set trainer.num_steps=800 --set trainer.val_check_interval=100 \
       --set trainer.checkpoint_every_n_steps=100
   CONFIG=configs/train_mydata.yaml sbatch scripts/slurm_train.sbatch --set run.name=mydata
   ```
   With `scale_steps_by_devices: true` (default) each process runs `num_steps / devices`
   optimizer steps (800 / 4 = 200 above), so keep `val_check_interval` and
   `checkpoint_every_n_steps` at or below that. The global batch is `batch_size x devices`; the
   learning rate is not rescaled.
6. **Monitor.** The job log (`%x_%j.out`) prints `Step N/M (...%) | Elapsed | ETA | Speed`
   every 100 steps. `logger.kind: wandb` needs the `wandb` extra and network access from the
   compute node; otherwise use `csv` or set `WANDB_MODE=offline`.

## DDP, devices and nodes

- More than one device uses Lightning DDP (`ddp_find_unused_parameters_true`). `devices` can be
  a positive integer, a list of GPU indices, or `-1` / `auto` (all visible GPUs, counted with
  `torch.cuda.device_count()`); the step scaling and the strategy use that count.
- The CLI trains on one node: it does not pass `num_nodes` to the Lightning `Trainer`.
  Multi-node training needs a code change in `training/train.py`.
- All processes of one run share one run directory. Under `srun` with one task per GPU (the
  template) it is `<checkpoint_dir>/<run.name>/job<SLURM_JOB_ID>.<SLURM_STEP_ID>/`; when a single
  process starts the others, it is the start time `YYYY-MM-DD_HHMMSS` (with `_1`, `_2`, ... if
  that directory exists). Only rank 0 writes `config.yaml`; with `data.norm: auto` it records the
  measured normalisation there.

## AMD GPUs (ROCm)

hipBLASLt fails on some matrix shapes on MI210 (`HIPBLAS_STATUS_INVALID_VALUE`).
`training/train.py` switches to plain hipBLAS when `torch.version.hip` is set, and the template
exports `TORCH_BLAS_PREFER_HIPBLASLT=0`. Keep both in your own scripts. Some AMD clusters
assign GPUs with the partition instead of `--gres`.

## Checkpoints and resuming

The run directory `<checkpoint_dir>/<run.name>/<stamp>/` holds `config.yaml`,
`checkpoints/best-epoch=EE-step=N.ckpt` (lowest `val/loss`, one kept),
`checkpoints/latest-step=N.ckpt` (every `checkpoint_every_n_steps`, one kept), `figures/`, and
`logs/` or `wandb/`.

**Resuming.** A job that hits its time limit continues from its last checkpoint with
`run.resume_from`. Lightning restores the weights, the optimiser, the step count and the
learning-rate schedule; the continuation writes to a new run directory (the new job's
`job<id>.<step>`):
```bash
CONFIG=configs/train_mydata.yaml sbatch scripts/slurm_train.sbatch --set run.name=mydata \
    --set run.resume_from=<checkpoint_dir>/mydata/job<old id>.0/checkpoints/latest-step=<N>.ckpt
```
Keep everything else the same: the config and `run.seed` (same train/validation split), the
number of GPUs and `trainer.num_steps`. The restored schedule keeps the original run length, so
raising `num_steps` does not extend the cosine; after the original end the learning rate climbs
back up. `latest-step=*.ckpt` is the most recent state (written every
`checkpoint_every_n_steps`), so at most that many steps are repeated.

## How to verify

- The short job's log shows the `[data]` line with the expected train/val sizes, step lines,
  and a `latest-step=*.ckpt` in rank 0's run directory.
- `sacct -j <jobid>` (or your site's tool) shows peak memory below the request.

## Common failure modes

| Symptom | Cause |
|---|---|
| out of host memory at start | `precomputed` data loaded once per process; raise `--mem` or use fewer GPUs per node |
| learning rate rises again after a resumed job passes the original end | `trainer.num_steps` raised on resume; resume with the original value |
| no validation or no `latest` checkpoint | `val_check_interval` / `checkpoint_every_n_steps` larger than `num_steps / devices` |
| `HIPBLAS_STATUS_INVALID_VALUE` | ROCm without the hipBLAS guards |
| GPUs idle, slow steps | training from the raw HDF5 (`neighbors` mode); pre-bake shards |
| `FileNotFoundError: No path configured for 'precomputed_h5'` | set the path key or `data.path` |
| shard paths broken after a move | re-run `shards_merge` where the shards now live |
