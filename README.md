# galaxy-counter

Code for **Learning What's Real: Disentangling Signal and Measurement Artifacts in
Multi-Sensor Data, with Applications to Astrophysics**
([arXiv:2604.09787](https://arxiv.org/abs/2604.09787)). If you use it, please cite the paper:
the BibTeX entry is under [Citation](#citation), and [CITATION.cff](CITATION.cff) has the same
metadata in machine-readable form.

When two instruments observe the same objects, every image mixes two things: the
object itself ("physics") and how the instrument saw it ("instrument": PSF, noise,
depth, calibration). This package trains a conditional generative model that
separates the two without labels. It learns to generate an object's image as seen by
one instrument from two inputs: the **same object seen by the other instrument**, and
a few **other objects seen by the same instrument** under the same conditions (nearby
on the sky). Only the first input can tell the model what the object is. Only the
second can tell it how this instrument saw the sky that night. So the encoder of the
first input learns a physics latent, and the encoder of the second learns an
instrument latent. The paper applies this to paired HSC and Legacy Survey galaxy
stamps, but the code works for any two instruments with overlapping observations.

## How it works

```
 same object, OTHER instrument                     physics tokens
   (B, C, H, W) ---------------> encoder_1 ------> (B, 4, 16) ----------+
                                 (ResNet-18)                            |
                                                                        +--> concatenated
 k other objects, SAME instrument                  instrument tokens    |    (B, (1+k)*4, 16);
   (B, k, C, H, W) ------------> encoder_2 ------> (B, k*4, 16) --------+    padded neighbours
                                 (ResNet-18)                                 zeroed by the mask
                                                                             |
                                                                             v
 noisy target x_t = (1-t)*noise + t*target, time t -------------> UNet with cross-attention
                                                                  in every block
                                                                             |
                                                                             v
                                              predicted velocity (trained on target - noise)
                                                                             |
                                       sampling: Euler steps from noise      v
                                                    generated view through the SAME instrument
```

Shapes are for the paper configuration: 48x48 stamps, 4 bands, `cross_attention_dim` 16,
so each image gives 2x2 = 4 tokens of width 16. The model is trained with flow matching
(a mean-squared error on the predicted velocity). Details: [docs/architecture.md](docs/architecture.md).

## What you can do with it

- **Counterfactual re-observation.** Keep the physics input, swap in neighbours from
  another part of the sky, and sample: you get the same object as the instrument
  would have seen it under those other conditions (`ConditionalFlowMatchingModule.sample`).
- **Instrument-independent similarity search.** Nearest neighbours in the physics
  latent find similar objects regardless of which survey imaged them
  (`galaxy_counter.retrieval`).
- **Property inference.** Small probes on the physics latent predict physical
  properties (size, shape, redshift, stellar mass); probes on the instrument latent
  predict observing conditions (PSF size, depth) (`galaxy_counter.downstream`).
- **Anomaly search on the physics latent.** Outliers in the physics latent are unusual
  objects rather than unusual observations. The package gives you the embeddings
  (`galaxy_counter.downstream.embed`); it does not ship an anomaly detector.

## Install

Python 3.10 or newer. Install the PyTorch build for your GPU (CUDA or ROCm) first if
the default `pip` wheel does not suit your machine. Then, from the repository root:

```bash
conda create -n galaxy-counter python=3.11 -y && conda activate galaxy-counter   # or a venv
pip install -e .            # core package
pip install -e ".[dev]"     # + pytest, to run the tests
```

Optional extras (defined in `pyproject.toml`):

| Extra | Installs | Needed for |
|---|---|---|
| `viz` | umap-learn, scienceplots | the validation UMAP (`model.num_umap_batches > 0`, as in the paper config), `galaxy_counter.downstream.umap_latents`, publication-style plots |
| `wandb` | wandb | `logger.kind: wandb` (the paper config uses it) |
| `geometric` | geomloss | the Sinkhorn loss, `model.lambda_geometric > 0` |
| `notebooks` | jupyter, umap-learn | the notebooks |
| `dev` | pytest, nbconvert, nbformat, ipykernel | tests |
| `all` | all of the above | |

## Quickstart: a toy survey on a CPU

The toy survey has the structure the method relies on and nothing else: objects with a
size, shape, flux and colour, seen by two instruments whose PSF and noise change from
field to field. Run these from the repository root (the config uses relative paths):

```bash
# 1. write the toy survey (generic two-instrument layout)
python -m galaxy_counter.data.synthetic            # -> outputs/toy/toy_survey.h5
python -m galaxy_counter.data.generic --check outputs/toy/toy_survey.h5   # optional sanity check

# 2. train a small model: 300 steps, several minutes on 4 CPU cores, about 2 GB RAM
python -m galaxy_counter.training.train --config configs/train_toy.yaml
#    checkpoints, config.yaml, figures and CSV logs -> outputs/checkpoints/toy/<timestamp>/

# 3. run the CPU test suite (a few minutes on 4 cores)
pytest
```

The 300 steps check that the pipeline runs end to end; they are too few to expect the
probes to show a clear split between the two latents. [Notebook 01](notebooks/01_quickstart.ipynb)
trains longer on a GPU and compares the probes with an untrained twin; on the command line, raise
`trainer.num_steps`.

The toy writer stores its images range-compressed (`0.1 * arcsinh(x / 0.1)`), as your own
data should be: without compression, bright galaxy cores sit tens of standard deviations above the
background and training is unstable. Its noise levels are low on purpose, so the images are
signal-dominated. See [docs/data_format.md](docs/data_format.md#3-generic-two-instrument-layout).

Any config key can be overridden from the command line, e.g.
`--set trainer.num_steps=50`, and `--dry-run` prints the resolved config without
training. See [docs/training.md](docs/training.md).

## Notebooks

| Notebook | What it shows |
|---|---|
| [01_quickstart](notebooks/01_quickstart.ipynb) | Toy survey, a short training (GPU, or a smoke test on a CPU), reconstructions, probes, latent maps, re-observe objects under other conditions |
| [02_architecture_tour](notebooks/02_architecture_tour.ipynb) | Each model component with its tensor shapes, the loss and sampling |
| [03_bring_your_own_data](notebooks/03_bring_your_own_data.ipynb) | Arrays -> generic HDF5 -> neighbour index -> check -> train -> probes |
| [04_pretrained_hsc_legacy](notebooks/04_pretrained_hsc_legacy.ipynb) | The paper checkpoint on real HSC/Legacy stamps (needs the data and the checkpoint) |

## Use it on your own data

You need two instruments that observe overlapping sets of objects, and a way to say
which objects were observed under the same conditions (sky position, exposure, night,
tile). Write your images to one HDF5 file in the generic layout
(`galaxy_counter.data.generic`), build the neighbour index
(`galaxy_counter.data.neighbor_index`), check the file, copy `configs/train_toy.yaml`
and adapt it. Start with [docs/adapting_to_new_data.md](docs/adapting_to_new_data.md)
and [notebook 03](notebooks/03_bring_your_own_data.ipynb).

Constraints to know up front:

- both instruments must give images with the same channel count and size (select or
  pad bands and resample beforehand);
- store images already preprocessed, including a range compression such as arcsinh (the
  training CLI only normalises them);
- `image_size` must be divisible by 8; `model_channels` must be a multiple of 32
  (GroupNorm with 32 groups); `channel_mult` must have exactly 4 entries (4 UNet levels).

## Reproduce or use the HSC x Legacy model

**Data and checkpoints.** The HSC x Legacy neighbours file has 468,197 objects: 103,741
seen by both surveys (the training anchors), the rest by one survey only (they serve
only as neighbours). The cross-matched pairs come from the public HuggingFace dataset
`Smith42/legacysurvey_hsc_crossmatched`. The neighbour index (up to 100 sky neighbours
within 0.05 deg per survey) was computed separately; its script is not in this repo.
The neighbours HDF5 (about 600 GB) and the trained checkpoints are **not distributed
with this repository; they are available from the authors on request.** File format:
[docs/data_format.md](docs/data_format.md).

**Paths.** Copy `configs/paths.example.yaml` to `configs/paths.yaml` (git-ignored) and
fill in your files. An environment variable `GALAXY_COUNTER_<KEY>` (e.g.
`GALAXY_COUNTER_NEIGHBORS_H5`) overrides the YAML file, which overrides the built-in
defaults. `python -m galaxy_counter.paths` prints what each key resolves to.

**Training.** `configs/train_paper.yaml` is the paper configuration: 48x48, 4 bands,
`model_channels` 128, `channel_mult` [1, 2, 4, 4], `cross_attention_dim` 16, 5
neighbours, no geometric loss, batch 64 per GPU, lr 1e-4, bf16-mixed on 4 GPUs (about
183M parameters). `data.mode` selects the dataset:

| `data.mode` | Reads | Use for |
|---|---|---|
| `precomputed` | pre-baked batches, loaded fully into RAM | paper-scale training (paper config) |
| `neighbors` | the raw neighbours HDF5, preprocessed on the fly | small runs, debugging |
| `neighbors_ram` | the same, raw arrays loaded into RAM first | when the raw file fits in memory |
| `generic` | any two instruments, generic layout | your own data, the toy survey |

```bash
# pre-bake batches once (reads the 'neighbors_h5' path), then merge them
python -m galaxy_counter.data.shards_save --out-dir /path/to/neighbor_batches --max-neighbors 5
python -m galaxy_counter.data.shards_merge --in-dir /path/to/neighbor_batches --out-dir /path/to
# set precomputed_h5 to /path/to/train_neighbors.vds, then train (or use scripts/slurm_train.sbatch)
python -m galaxy_counter.training.train --config configs/train_paper.yaml
```

The paper config uses `lr_schedule: cosine` (the default). The published runs used
`paper`, which has a quirk: the learning rate alternates between its value and 0 at every
epoch boundary. Set `lr_schedule: paper` only to reproduce them exactly. Details in
[docs/training.md](docs/training.md).

Each run writes to one directory, `<checkpoint_dir>/<run.name>/<YYYY-MM-DD_HHMMSS>/` (with a
suffix `_1`, `_2`, ... if that directory exists), or `.../job<SLURM_JOB_ID>.<step>/` when `srun`
starts one task per GPU; rank 0 writes the resolved `config.yaml` there. A stopped run continues
from a checkpoint with `--set run.resume_from=<run dir>/checkpoints/latest-step=N.ckpt`:
weights, optimiser, step and learning-rate schedule are restored, and the continuation gets a
new run directory. Keep the rest of the config, including `trainer.num_steps`, unchanged
([docs/training.md](docs/training.md#resuming-a-run)).

**Loading a checkpoint.** The published checkpoints were trained with the authors'
research code. They load with `load_checkpoint`, which refuses checkpoints of model
variants this package does not implement:

```python
from galaxy_counter.models.flow_matching import load_checkpoint
from galaxy_counter.downstream.embed import encode

model = load_checkpoint("model.ckpt")           # eval mode, on CPU
# images: (N, 4, 48, 48), preprocessed and normalised exactly as in training
physics, instrument = encode(model, images)     # (N, 64) each: 4 tokens x 16

# re-observe: other_view (B, 4, 48, 48), neighbours (B, k, 4, 48, 48), masks (B, k) bool
generated = model.sample(other_view, neighbours, masks)   # Euler integration from noise
```

**Latent maps.** `galaxy_counter.downstream.umap_latents` draws the paper-style UMAP maps
of the physics and instrument latents (both views of each object in one map, a few objects
joined across instruments) and reports the *pair distance ratio*: how close the two views of
one object are compared with random pairs (well below 1 = the latent matches objects across
instruments). It works on the neighbours file and on any file in the generic layout; it
needs the `viz` extra:

```bash
python -m galaxy_counter.downstream.umap_latents --checkpoint model.ckpt --layout hsc_legacy \
    --n 4096 --color-by legacy_PSFSIZE_G --out outputs/umap/umap_hsc_legacy.png
```

The same functions are available from Python (`latent_umaps`, `plot_latent_umaps`,
`pair_distance_ratio`, `embed_hsc_legacy`); see [docs/evaluation.md](docs/evaluation.md#latent-maps-umap_latents).

**Evaluation.** `galaxy_counter.downstream` contains the development evaluation
pipeline: `prepare_embeddings` -> `train_probes` -> `plot_r2`, on an 8,192-galaxy
paired subset (called MMU in the code), PROVABGS x Legacy, and 4,096 objects of the
neighbours file. Each probe is compared with the same probe on an untrained model of the
checkpoint's architecture and on random N(0, 1) embeddings.

> **Caveat.** The final downstream table in the paper came from a later, unified
> evaluation on a single set of 5,469 cross-matched galaxies, run with the research
> code. That evaluation is not part of this repository, and this pipeline does not
> reproduce the paper table.

See [docs/evaluation.md](docs/evaluation.md) for the commands, the retrieval tools and
the contrastive baseline.

## Working with coding agents

[AGENTS.md](AGENTS.md) is written for coding agents and the people directing them: the
mental model, invariants, where each change goes, verification commands, and a prompt
template for adapting the method to new data. Task recipes (new instrument pair, other
image sizes or bands, ablations, cluster training, debugging) are in
[docs/agent_recipes/](docs/agent_recipes/README.md).

## Repository map

| Path | Contents |
|---|---|
| `src/galaxy_counter/` | the package (below) |
| `configs/` | `train_paper.yaml`, `train_toy.yaml`, `paths.example.yaml` |
| `scripts/` | shell wrappers for the CLIs and a SLURM template (`slurm_train.sbatch`) |
| `notebooks/` | tutorials (above) |
| `tests/` | CPU test suite on toy data |
| `docs/` | documentation (below) |
| `data/metadata/` | row-map CSVs used by the HSC x Legacy downstream evaluation |
| `experiments/` | research scripts kept for reference, not maintained ([experiments/README.md](experiments/README.md)) |

| Subpackage | Contents |
|---|---|
| `paths.py` | where data and outputs live (env vars, `configs/paths.yaml`, defaults) |
| `data/` | datasets (HSC x Legacy neighbours, pre-baked shards, generic layout), preprocessing, normalisation, neighbour index, toy surveys |
| `models/` | `ConditionalFlowMatchingModule` and `load_checkpoint` (`flow_matching.py`; the old name `double_train_fm_neighbors.py` is an alias) |
| `training/` | the config-driven training CLI (`train.py`) |
| `downstream/` | embedding extraction, probes, latent UMAP maps, the HSC x Legacy evaluation pipeline |
| `retrieval/` | nearest-neighbour search in the physics and instrument latents, plots |
| `baselines/contrastive/` | the contrastive dual-encoder baseline |
| `viz.py` | plotting helpers for multi-band images |

A file-by-file explanation is in [docs/codebase_tour.md](docs/codebase_tour.md).

## Documentation

| Document | Read it to |
|---|---|
| [docs/architecture.md](docs/architecture.md) | understand or modify the model |
| [docs/training.md](docs/training.md) | train: config keys, data modes, multi-GPU, SLURM |
| [docs/evaluation.md](docs/evaluation.md) | embed, probe, draw latent maps, search, generate counterfactuals |
| [docs/data_format.md](docs/data_format.md) | see every file format the package reads or writes |
| [docs/adapting_to_new_data.md](docs/adapting_to_new_data.md) | apply the method to your own instruments |
| [docs/codebase_tour.md](docs/codebase_tour.md) | find your way around the code |
| [AGENTS.md](AGENTS.md), [docs/agent_recipes/](docs/agent_recipes/README.md) | direct a coding agent |
| [experiments/README.md](experiments/README.md) | see what the research scripts are |

## Citation

If you use this code, please cite the paper
([arXiv:2604.09787](https://arxiv.org/abs/2604.09787); also in [CITATION.cff](CITATION.cff)):

```bibtex
@misc{mercaderperez2026learningwhatsrealdisentangling,
      title={Learning What's Real: Disentangling Signal and Measurement Artifacts in Multi-Sensor Data, with Applications to Astrophysics}, 
      author={Pablo Mercader-Perez and Carolina Cuesta-Lazaro and Daniel Muthukrishna and Jeroen Audenaert and V. Ashley Villar and David W. Hogg and Marc Huertas-Company and William T. Freeman},
      year={2026},
      eprint={2604.09787},
      archivePrefix={arXiv},
      primaryClass={astro-ph.IM},
      url={https://arxiv.org/abs/2604.09787}, 
}
```

## License

MIT. See [LICENSE](LICENSE).
