#!/bin/bash
# Submit all 10 training jobs (2 branches x 5 folds) to the cluster at once.
# They run in parallel as GPUs free up. Finished runs skip themselves, so
# running this again only resubmits what is missing or interrupted.
#
# CSC2529 Computational Imaging
# Sebastian Medrea
#
# Usage (from the project folder): bash hpc/submit_all.sh

mkdir -p logs

for FOLD in 0 1 2 3 4; do
    for BRANCH in unet log; do
        sbatch --job-name="${BRANCH}_f${FOLD}" hpc/train_fold.sh $BRANCH $FOLD
    done
done

squeue -u $USER
