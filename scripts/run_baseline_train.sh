#!/usr/bin/env bash
set -euo pipefail
python -m galaxy_counter.baselines.contrastive.train "$@"
