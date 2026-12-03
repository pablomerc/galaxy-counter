# Agent recipes

Step-by-step task guides for coding agents and the people directing them. Each recipe lists
the goal, the inputs you need, the steps with exact commands and files, how to verify the
result, and common failure modes. Read [AGENTS.md](../../AGENTS.md) first: it has the mental
model, the invariants and the verification commands that every recipe relies on.

| Recipe | Use it when you want to |
|---|---|
| [new_instrument_pair.md](new_instrument_pair.md) | train and probe the model on two instruments of your own, end to end (generic layout) |
| [change_image_size_or_bands.md](change_image_size_or_bands.md) | use another stamp size or channel count; understand token counts and normalisation |
| [add_probe_targets.md](add_probe_targets.md) | probe new labels, on generic data or in the HSC x Legacy pipeline |
| [run_ablations.md](run_ablations.md) | run random neighbours, geometric loss, LR schedule, neighbour count, encoder init, and baselines |
| [use_pretrained_checkpoint.md](use_pretrained_checkpoint.md) | load a checkpoint, extract embeddings, draw latent maps, sample, and re-observe objects under other conditions |
| [cluster_training.md](cluster_training.md) | train at scale: pre-baked shards, SLURM, multi-GPU, AMD GPUs, checkpoints and resuming |
| [debug_training.md](debug_training.md) | find out why a run fails, produces NaNs, runs slowly or does not learn |

How to use a recipe with an agent: name it in the prompt, for example "Follow
docs/agent_recipes/new_instrument_pair.md for my data, described below". The prompt template
at the end of [AGENTS.md](../../AGENTS.md#prompt-template) lists what the agent needs to know
about your data and compute.

All commands assume the package is installed (`pip install -e ".[dev]"`) and are run from the
repository root. Without an install, prefix them with `PYTHONPATH=src`.

Background reading for humans: [architecture](../architecture.md), [training](../training.md),
[data formats](../data_format.md), [evaluation](../evaluation.md),
[adapting to new data](../adapting_to_new_data.md), [codebase tour](../codebase_tour.md).
