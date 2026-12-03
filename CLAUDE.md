# CLAUDE.md

Read [AGENTS.md](AGENTS.md) first: mental model, invariants, where changes go, and the
verification commands to run after every change. Task recipes: [docs/agent_recipes/](docs/agent_recipes/README.md).

Tips for coding agents:

- Keep heavy work off shared login nodes. Submit training, shard baking and embedding jobs
  with `sbatch` (template: `scripts/slurm_train.sbatch`); in the foreground shell run only
  `--dry-run`, `--check`, `pytest -q` and short toy runs. Foreground commands can time out; a
  long run belongs in a batch job. A job that hits its time limit continues with
  `--set run.resume_from=<run dir>/checkpoints/latest-step=N.ckpt` and the same config.
- Plan before editing `src/`. Most adaptations need only a data file and a new config.
- Never commit data or checkpoints, and never change the paper defaults without saying so.
