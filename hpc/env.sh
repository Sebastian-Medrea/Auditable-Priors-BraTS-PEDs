#!/bin/bash
# Shared settings for every script in hpc/. Edit BASE once if your folders
# live somewhere else (e.g. lab project storage instead of your home folder).
#
# CSC2529 Computational Imaging
# Sebastian Medrea

BASE=$HOME/csc2529

export nnUNet_raw=$BASE/nnUNet_raw
export nnUNet_preprocessed=$BASE/nnUNet_preprocessed
export nnUNet_results=${nnUNet_results:-$BASE/nnUNet_results}

# Your clone of IMICSLab/MICCAI-BraTS-PEDs-2026 (setup_trainers.sh copies its trainers)
export MICCAI_REPO=$BASE/code/MICCAI-BraTS-PEDs-2026

export DATASET_ID=202610

# Epochs per run. A value set on the command line wins, e.g.
#   NNUNET_EPOCHS=3 sbatch hpc/train_fold.sh unet 0   (timing test)
export NNUNET_EPOCHS=${NNUNET_EPOCHS:-800}

# Worker processes: data augmentation during training, and export at the final
# validation. Each export worker holds a full probability map in memory, so lower
# nnUNet_def_n_proc if a job is killed right after "predicting <case>".
export nnUNet_n_proc_DA=10
export nnUNet_def_n_proc=4

# torch.compile speeds training up but needs a few minutes at the start of each run.
# If a run crashes with a compile / triton error, uncomment this line.
# export nnUNet_compile=f

# Python 3.10 environment built from the MICCAI repo's
# requirements/nnunetv2_training_freeze.txt (see README, step 3).
# If the cluster needs modules first, add them here, e.g.  module load python/3.10
source $BASE/venvs/nnunet/bin/activate
