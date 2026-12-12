#!/bin/bash
#SBATCH --job-name=peds_export
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/export_%j.out
#
# Rebuild the sample cases with their fold parameters and save their cropped
# arrays for the figures and Table 2 (sample_cases/).
# CPU only. Use the same #SBATCH partition line as your post-hoc job if needed.
#
# CSC2529 Computational Imaging
# Sebastian Medrea
#
# Usage (from the project folder): sbatch hpc/export_cases.sh

set -e
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/hpc"
source "$HPC_DIR/env.sh"
cd "$HPC_DIR/.."

python export_cases.py --config config.yaml --n_jobs 4
