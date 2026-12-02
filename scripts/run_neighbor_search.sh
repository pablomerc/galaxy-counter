#!/usr/bin/env bash
set -euo pipefail
python -m galaxy_counter.retrieval.build_latents "$@"
