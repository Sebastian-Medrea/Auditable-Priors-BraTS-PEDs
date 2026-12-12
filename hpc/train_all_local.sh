#!/bin/bash
# Train every branch and fold one after another on a single GPU (no scheduler),
# e.g. your own machine or an interactive GPU session.
#
# Goes fold by fold (fold 0 both branches, then fold 1, ...), so after the
# first pair finishes the post-hoc pipeline can already run on those cases.
# Safe to rerun after a crash or reboot: train_fold.sh skips finished runs
# and resumes interrupted ones.
#
# CSC2529 Computational Imaging
# Sebastian Medrea
#
# Usage (from the project folder, inside tmux):
#   bash hpc/train_all_local.sh 2>&1 | tee -a logs/train_all.log

mkdir -p logs

for FOLD in 0 1 2 3 4; do
    for BRANCH in unet log; do
        bash hpc/train_fold.sh $BRANCH $FOLD
    done
done
