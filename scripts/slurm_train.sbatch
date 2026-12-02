#!/bin/bash
# SLURM template for training on one node with several GPUs. Edit the #SBATCH lines
# for your cluster, then:   sbatch scripts/slurm_train.sbatch [--set key=value ...]
#
#SBATCH --job-name=galaxy-counter
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4          # one task per GPU (Lightning DDP)
#SBATCH --gres=gpu:4                 # NVIDIA clusters; AMD clusters often give GPUs with the partition
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G                   # the precomputed dataset is loaded into RAM
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
# #SBATCH --partition=<your-gpu-partition>

set -eo pipefail
# conda activate torchenv            # or: source /path/to/venv/bin/activate

# AMD MI210: hipBLASLt fails on some shapes; prefer plain hipBLAS (harmless elsewhere).
export TORCH_BLAS_PREFER_HIPBLASLT=0

cd "${SLURM_SUBMIT_DIR:-.}"
CONFIG="${CONFIG:-configs/train_paper.yaml}"
srun python -m galaxy_counter.training.train --config "$CONFIG" --set trainer.devices=4 "$@"
