#!/usr/bin/env bash
# Train the flow-matching model. Extra arguments go to the training CLI, e.g.
#   scripts/run_neighbors_train.sh --set trainer.devices=1
#   CONFIG=configs/train_toy.yaml scripts/run_neighbors_train.sh
set -euo pipefail
python -m galaxy_counter.training.train --config "${CONFIG:-configs/train_paper.yaml}" "$@"
