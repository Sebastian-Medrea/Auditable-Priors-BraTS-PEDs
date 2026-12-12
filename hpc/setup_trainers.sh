#!/bin/bash
# One-time setup: make the MICCAI custom trainers visible to nnU-Net.
#
# nnU-Net finds a trainer by scanning its own installed folder
# (nnunetv2/training/nnUNetTrainer/). Appending a path at runtime, as the
# repo's run_nnunet_spawn.py does, does not change that scan in nnU-Net 2.7.0,
# so the reliable fix is to copy the trainers into the installed package.
# Rerun this if you reinstall nnU-Net or edit a trainer file.
#
# CSC2529 Computational Imaging
# Sebastian Medrea
#
# Usage: bash hpc/setup_trainers.sh

set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"

NNUNET_DIR=$(python -c "import nnunetv2, os; print(os.path.dirname(nnunetv2.__file__))")
TARGET=$NNUNET_DIR/training/nnUNetTrainer/my_trainers

cp -r "$MICCAI_REPO/training/nnunet/my_trainers" "$NNUNET_DIR/training/nnUNetTrainer/"
cp "$HERE/trainers.py" "$TARGET/"

echo "Trainers copied to $TARGET"
ls "$TARGET"
