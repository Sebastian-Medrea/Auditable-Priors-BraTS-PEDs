#!/bin/bash
#SBATCH --job-name=peds_train
#SBATCH --partition=gen_gpu
#SBATCH --exclude=cn500
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%x_%j.out
#
# Train one branch on one fold. --npz makes nnU-Net save the out-of-fold
# probability maps the post-hoc pipeline reads.
# If your cluster needs a partition, add a line like:  #SBATCH --partition=gpu
#
# Safe to resubmit: a finished run is skipped, an interrupted one continues
# from its last checkpoint (saved every 10 epochs).
#
# CSC2529 Computational Imaging
# Sebastian Medrea
#
# Usage (from the project folder):
#   sbatch hpc/train_fold.sh unet 0        Branch 1 (weighted U-Net), fold 0
#   sbatch hpc/train_fold.sh log 0         Branch 2 (LoG ResEnc-M), fold 0
#   bash hpc/train_fold.sh unet 0          Same, without the scheduler (own GPU)
#
# Timing test: NNUNET_EPOCHS=3 sbatch hpc/train_fold.sh unet 0

BRANCH=$1
FOLD=$2

# Under sbatch the script runs from a copy, so find the project from the submit folder
HPC_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/hpc"
source "$HPC_DIR/env.sh"

RESULTS=$nnUNet_results/Dataset${DATASET_ID}_BratsPedsTCIA

if [ "$BRANCH" = "unet" ]; then
    ARGS="-tr nnUNetTrainer_Gamma07_Weighted_Short"
    RUN_DIR=$RESULTS/nnUNetTrainer_Gamma07_Weighted_Short__nnUNetPlans__3d_fullres/fold_$FOLD
elif [ "$BRANCH" = "log" ]; then
    ARGS="-tr nnUNetTrainer_LoG_GammaInit07_Short -p nnUNetResEncUNetMPlans"
    RUN_DIR=$RESULTS/nnUNetTrainer_LoG_GammaInit07_Short__nnUNetResEncUNetMPlans__3d_fullres/fold_$FOLD
else
    echo "Unknown branch '$BRANCH' (use unet or log)"
    exit 1
fi

# A finished run has its final checkpoint and its validation summary
if [ -f "$RUN_DIR/checkpoint_final.pth" ] && [ -f "$RUN_DIR/validation/summary.json" ]; then
    echo "$(date '+%F %T')  $BRANCH fold $FOLD already done, skipping"
    exit 0
fi

# Any checkpoint means an earlier run was interrupted, so continue it
CONTINUE=""
if ls "$RUN_DIR"/checkpoint_*.pth > /dev/null 2>&1; then
    CONTINUE="--c"
fi

echo "$(date '+%F %T')  starting $BRANCH fold $FOLD, $NNUNET_EPOCHS epochs $CONTINUE"
nnUNetv2_train $DATASET_ID 3d_fullres $FOLD $ARGS --npz $CONTINUE
STATUS=$?

# Save the exit code first: $(date) below would overwrite $?
if [ $STATUS -eq 0 ]; then
    echo "$(date '+%F %T')  $BRANCH fold $FOLD finished"
else
    echo "$(date '+%F %T')  $BRANCH fold $FOLD FAILED (exit $STATUS), resubmit to resume"
fi

exit $STATUS
