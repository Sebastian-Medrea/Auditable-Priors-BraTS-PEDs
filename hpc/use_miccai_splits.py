"""
Give the retrained networks the same 5 folds as our MICCAI submission.

CSC2529 Computational Imaging
Sebastian Medrea

All 257 labeled TCIA training cases were also in our MICCAI training set, so
each one keeps the fold it had there. Any case the MICCAI split does not know
(e.g. labeled validation cases, if the download has them) goes to the
currently smallest fold, keeping all scans of one patient together.

Run after preprocess.sh and before the first training job. nnU-Net uses
splits_final.json if it exists and only makes a random split if it does not.

Usage:
    python hpc/use_miccai_splits.py
"""

import json
import os
from pathlib import Path


DATASET = 'Dataset202610_BratsPedsTCIA'
MICCAI_SPLITS = 'training/nnunet/models/nnUNet/nnUNet_preprocessed/Dataset202601_BratsPeds/splits_final.json'


def patient_of(case):
    '''
    BraTS-PED-00001-000 -> BraTS-PED-00001 (the last part is the scan).
    '''

    return case.rsplit('-', 1)[0]


def main():
    '''
    Build splits_final.json for this dataset from the MICCAI folds.
    '''

    labels_dir = Path(os.environ['nnUNet_raw']) / DATASET / 'labelsTr'
    cases = sorted(p.name.replace('.nii.gz', '') for p in labels_dir.glob('*.nii.gz'))

    with open(Path(os.environ['MICCAI_REPO']) / MICCAI_SPLITS) as f:
        miccai = json.load(f)

    miccai_fold = {case: i for i, split in enumerate(miccai) for case in split['val']}
    patient_fold = {patient_of(c): k for c, k in miccai_fold.items()}

    folds = [[] for _ in miccai]
    new_cases = []

    for case in cases:
        fold = miccai_fold.get(case, patient_fold.get(patient_of(case)))

        if fold is None:
            new_cases.append(case)

        else:
            folds[fold].append(case)

    # Cases the MICCAI split never saw: smallest fold first, patients kept together
    for case in new_cases:
        patient = patient_of(case)

        if patient not in patient_fold:
            patient_fold[patient] = min(range(len(folds)), key=lambda k: len(folds[k]))

        folds[patient_fold[patient]].append(case)

    splits = [{'train': sorted(c for j, f in enumerate(folds) if j != k for c in f), 'val': sorted(fold)}
              for k, fold in enumerate(folds)]

    out = Path(os.environ['nnUNet_preprocessed']) / DATASET / 'splits_final.json'
    
    with open(out, 'w') as f:
        json.dump(splits, f, indent=4)

    print(f"  {len(cases)} cases: {len(cases) - len(new_cases)} kept their MICCAI fold, "
          f"{len(new_cases)} newly assigned")
    print(f"  Fold sizes: {[len(f) for f in folds]}")
    print(f"  Written to {out}")


if __name__ == '__main__':
    main()
