"""
The two nnU-Net branches from our MICCAI BraTS-PEDs 2026 submission, set up
for retraining on the public data on the SickKids cluster.

CSC2529 Computational Imaging
Sebastian Medrea

These subclasses only change how many epochs to train (read from NNUNET_EPOCHS,
800 for this project) and save a checkpoint every 10 epochs so a cluster job
that hits its time limit can resume. The architecture, loss, class weights,
gamma initialization and LoG input layer are inherited unchanged from the
MICCAI trainers. nnU-Net's poly learning-rate schedule reads num_epochs, so it
follows the epoch count automatically.

hpc/setup_trainers.sh copies this file, together with the MICCAI repo's own
trainers, into the installed nnU-Net package so nnUNetv2_train can find it.
"""

import os

import torch

from nnunetv2.training.nnUNetTrainer.my_trainers.nnUNet_Gama07_Weighted import (
    nnUNetTrainer_Gamma07_Weighted,
)
from nnunetv2.training.nnUNetTrainer.my_trainers.nnUNet_LoG_GammaInit07 import (
    nnUNetTrainer_LoG_GammaInit07,
)


# Save a resumable checkpoint every 10 epochs instead of nnU-Net's 50, so a job
# that is stopped by the cluster loses minutes of training rather than hours
SAVE_EVERY = 10


def num_epochs():
    '''
    Number of training epochs, read from the environment.
    '''

    return int(os.environ.get('NNUNET_EPOCHS', 800))


class nnUNetTrainer_Gamma07_Weighted_Short(nnUNetTrainer_Gamma07_Weighted):
    '''
    Branch 1: vanilla nnU-Net, gamma = 0.7 init, weighted Dice + CE.
    '''

    # nnU-Net reads the argument names of __init__ to save them in the checkpoint,
    # so the signature has to be spelled out (no *args / **kwargs)
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = num_epochs()
        self.save_every = SAVE_EVERY


class nnUNetTrainer_LoG_GammaInit07_Short(nnUNetTrainer_LoG_GammaInit07):
    '''
    Branch 2: ResEnc-M nnU-Net with the LoG input layer, gamma = 0.7 init.
    '''

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = num_epochs()
        self.save_every = SAVE_EVERY
