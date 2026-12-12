#!/bin/bash
#SBATCH --job-name=peds_preprocess
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/preprocess_%j.out
#
# Plan and preprocess the dataset once for both branches.
# Branch 1 uses the default plans; branch 2 uses the ResEnc-M planner.
# Edit the #SBATCH lines to match your cluster's scheduler and partitions.
#
# CSC2529 Computational Imaging
# Sebastian Medrea
#
# Usage (from the project folder): sbatch hpc/preprocess.sh

set -e
# Under sbatch the script runs from a copy, so find the project from the submit folder
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/hpc"
source "$HPC_DIR/env.sh"

# -npfp / -np are worker counts. Each worker holds a whole case in memory, so if
# this hangs with no progress, a worker was probably killed for memory: lower them.
nnUNetv2_plan_and_preprocess -d $DATASET_ID -c 3d_fullres --verify_dataset_integrity -npfp 4 -np 4

# ResEnc-M reuses the same preprocessed data, so this second call only writes a plans file
nnUNetv2_plan_and_preprocess -d $DATASET_ID -c 3d_fullres -pl nnUNetPlannerResEncM -npfp 4 -np 4
