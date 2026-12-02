#!/usr/bin/env bash
set -euo pipefail
python -m galaxy_counter.downstream.train_probes "$@"
