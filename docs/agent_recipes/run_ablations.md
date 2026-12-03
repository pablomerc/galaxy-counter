# Recipe: run ablations

**Goal.** Change one ingredient of the method at a time, train, and compare the latents with
the same probes. Each ablation below says how to switch it, in which data modes it works, and
what it tests.

**Inputs needed.** A working config (`configs/train_<name>.yaml`) that already trains, the
data, a probe set (labels for physics and for conditions), and compute for several runs.

## Protocol

1. Change one thing per run. Keep `run.seed`, `trainer.num_steps`, batch size and data fixed.
2. Give every run its own `run.name`; the run directory is `<checkpoint_dir>/<run.name>/<timestamp>/`.
3. Evaluate every run with the same probes, the same objects and the same normalisation, and
   always next to an untrained model of the same architecture.
4. Repeat the key comparisons with 2 or 3 values of `run.seed` before reading small differences.

## The ablations

| Ablation | How to switch it | Modes | What it tests |
|---|---|---|---|
| Random neighbours | `--set data.random_neighbors=true` | `generic` only (ignored elsewhere) | neighbours become random rows of the same instrument that in general do not share conditions with the target: does the instrument latent need real same-condition neighbours? |
| Geometric loss | `--set model.lambda_geometric=0.3` (paper: 0) | all | adds a Sinkhorn loss between `encoder_1` embeddings of the target and of the other view; needs `pip install -e ".[geometric]"` |
| LR schedule | `--set model.lr_schedule=paper` (or `cosine`, `linear`, `constant`) | all | `paper` reproduces the published runs, where the LR alternates between `lr` and 0 every epoch |
| Neighbour count k | `--set data.max_neighbors=1` (or 3, 10, ...) | `generic`, `neighbors`, `neighbors_ram`; shards: re-bake with `shards_save --max-neighbors` | how many same-condition images the instrument encoder needs; the sequence has `(1+k)*S` tokens |
| Encoder init | `--set model.encoder_zero_init_last=false` (paper: `true`; if your config sets `false`, as `configs/train_toy.yaml` does, flip it to `true`) | all | whether timm's zero-initialised residual branches slow the encoders down ([AGENTS.md](../../AGENTS.md#encoder-initialisation-zero_init_last)) |
| Untrained baseline | no training | all | how much random convolutional features already carry |
| Pixel baseline | `prepare_pixel_baseline`, `train_probes_pixel_baseline` | HSC x Legacy | whether the instrument latent beats per-channel mean and std of the pixels |
| Contrastive baseline | `python -m galaxy_counter.baselines.contrastive.train` | pre-baked shards (built for HSC x Legacy; 4 channels hard-coded) | two ResNet-18 encoders (pooled, 256-d) trained with contrastive losses instead of generation |

Run them as separate jobs, for example:

```bash
CFG=configs/train_mydata.yaml
python -m galaxy_counter.training.train --config $CFG --set run.name=base
python -m galaxy_counter.training.train --config $CFG --set run.name=random-nb --set data.random_neighbors=true
python -m galaxy_counter.training.train --config $CFG --set run.name=geom0.3 --set model.lambda_geometric=0.3
python -m galaxy_counter.training.train --config $CFG --set run.name=k1 --set data.max_neighbors=1
python -m galaxy_counter.training.train --config $CFG --set run.name=lr-paper --set model.lr_schedule=paper
python -m galaxy_counter.training.train --config $CFG --set run.name=init-active --set model.encoder_zero_init_last=false
# if $CFG already sets encoder_zero_init_last: false (configs/train_toy.yaml does), the line
# above repeats the base run; flip it instead: --set model.encoder_zero_init_last=true
```

On a cluster, submit each line as its own job
(`CONFIG=$CFG sbatch scripts/slurm_train.sbatch --set ...`; without `CONFIG` the template
trains `configs/train_paper.yaml`). Check each one first with `--dry-run`.

Notes per ablation:

- **Random neighbours.** The draw is fixed per anchor (seeded by `run.seed` and the anchor
  position). Reconstructions still work; the instrument latent should learn much less.
- **LR schedule.** With `paper`, about half the optimizer steps apply no update and the
  period is one epoch, so it changes with dataset size, batch size and GPU count. Compare it to
  `cosine` at the same `num_steps`.
- **Encoder init.** `--set model.encoder_zero_init_last=false` starts both encoders with
  their residual branches active, so an untrained encoder already sees the whole stamp; the
  default `true` is the paper behaviour. A config copied from `configs/train_toy.yaml` already
  sets `false`; there the ablation is `true`. The setting is stored in the checkpoint, so an
  untrained twin built from `model.hparams` (and the one `prepare_embeddings` builds) uses it
  too. Use the same setting for the untrained baseline, since it decides what an untrained
  encoder sees.
- **Untrained baseline.** Generic data: build it from the trained model's hyperparameters under
  a fixed seed, `torch.manual_seed(0); ConditionalFlowMatchingModule(**dict(model.hparams)).eval()`
  (code in [add_probe_targets.md](add_probe_targets.md)). HSC x Legacy: `prepare_embeddings`
  writes `*_untrained` embeddings automatically, from the checkpoint's own hyperparameters and
  seeded with `--seed`, and `train_probes` reports them next to probes on random N(0, 1)
  embeddings (`r2_untrained`, `r2_random`).
- **Pixel baseline** (HSC x Legacy):
  `python -m galaxy_counter.downstream.prepare_pixel_baseline` then
  `python -m galaxy_counter.downstream.train_probes_pixel_baseline` (both take `--output-dir`).
- **Contrastive baseline.** No command-line options: it reads the `precomputed_h5` path, and its
  settings (300,000 steps, batch 64, one device, lr 1e-4) are hard-coded in
  `baselines/contrastive/train.py`. It always logs to Weights & Biases (install the `wandb`
  extra; `WANDB_MODE=offline` without network). Evaluate it with
  `python -m galaxy_counter.baselines.contrastive.prepare_embeddings --checkpoint <ckpt> --suffix <s>`,
  then `baselines.contrastive.train_probes --suffix <s>` and `baselines.contrastive.plot_r2 --suffix <s>`
  (same `<s>` throughout). Its default `--datasets` includes `hsc_provabgs`, which needs the
  `hsc_provabgs_train_fits` path.

## Comparing runs

For generic data, loop over the run directories and probe each latest checkpoint:

```python
from pathlib import Path
from galaxy_counter.data.generic import GenericNeighborsDataset, compute_norm_stats
from galaxy_counter.downstream.embed import load_model, embed_generic_dataset
from galaxy_counter.downstream.probe import probe_table

h5 = "data/my_pairs.h5"
ds = GenericNeighborsDataset(h5, norm=compute_norm_stats(h5))      # the training norm for norm: auto
a, b = ds.survey_names
all_labels = ds.labels(["<physics_col>", "<condition_col>"])     # anchor order
for run in ("base", "random-nb", "geom0.3", "k1", "lr-paper", "init-active"):
    ckpt = sorted(Path("outputs/checkpoints", run).glob("*/checkpoints/latest-step=*.ckpt"))[-1]
    emb = embed_generic_dataset(load_model(ckpt), ds, max_items=4000)
    labels = {k: v[: len(emb["rows"])] for k, v in all_labels.items()}
    print(run, probe_table({"physics": emb[f"physics_{a}"], "instrument": emb[f"instrument_{a}"]},
                           labels, kind="ridge"), sep="\n")
```

Also compare `val/mse` at the same step (`logs/version_0/metrics.csv` with `logger.kind: csv`)
and the pair distance ratio printed by `python -m galaxy_counter.downstream.umap_latents`
(inside the loop above: `latent_umaps(emb, ds.survey_names)["ratios"]`, or
`pair_distance_ratio(emb[f"physics_{a}"], emb[f"physics_{b}"])` without UMAP).

## How to verify

- `--dry-run` shows the changed key for each run, and every run directory's `config.yaml`
  differs from the base run's in that key only (plus `run.name` and `model.figures_dir`).
- The untrained baseline uses the same architecture and `encoder_zero_init_last` as the run.

## Common failure modes

| Symptom | Cause |
|---|---|
| random-neighbour run identical to base | not in `generic` mode: the key is ignored elsewhere |
| `ModuleNotFoundError: No module named 'geomloss'` | `lambda_geometric > 0` without the `geometric` extra |
| `k` change has no effect | `precomputed` mode: neighbours are fixed in the shards |
| baseline numbers look too good or too bad | untrained model with another architecture or init than the trained one |
