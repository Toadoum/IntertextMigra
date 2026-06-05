#!/bin/bash
#SBATCH --job-name=intxt_full
#SBATCH --partition=quad_rtx_8000
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=logs/full_%j.log
#SBATCH --error=logs/full_%j.err
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "${VENV:-$HOME/venvs/dlora/bin/activate}"
cd "$(dirname $(realpath $0))/.."
mkdir -p logs
python3 -m intertextmigra --config configs/cluster_offline.yaml
