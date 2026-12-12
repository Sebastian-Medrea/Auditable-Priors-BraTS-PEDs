"""
Convert the public BraTS-PEDs training data into an nnU-Net raw dataset.

CSC2529 Computational Imaging
Sebastian Medrea

Expects the standard BraTS folder layout (one folder per case), as in the TCIA download:
    <input_dir>/BraTS-PED-00001-000/BraTS-PED-00001-000-t1c.nii.gz
                                   .../-t1n, -t2f, -t2w, -seg.nii.gz

Writes:
    <nnUNet_raw>/Dataset<ID>_<NAME>/imagesTr/<case>_0000.nii.gz ... _0003.nii.gz
    <nnUNet_raw>/Dataset<ID>_<NAME>/labelsTr/<case>.nii.gz
    <nnUNet_raw>/Dataset<ID>_<NAME>/dataset.json

BraTS releases are already skull-stripped and co-registered at 1 mm, so no
extra preprocessing is done here.

Before training, read the label check this script prints. The pipeline assumes
1 = ET, 2 = NET, 3 = CC, 4 = ED (the 2026 challenge convention). If the public
release uses a different numbering, edit LABEL_MAP below and run again.

Several input folders can be given (e.g. the training and validation folders).
Only cases that have a segmentation are used, so unlabeled cases are skipped.

Usage:
    python hpc/prepare_dataset.py --input /path/to/training /path/to/validation --output $nnUNet_raw
"""

import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage


# Channel order must match the MICCAI repo's dataset.json (t1c, t1n, t2f, t2w)
MODALITIES = ['t1c', 't1n', 't2f', 't2w']
LABEL_NAMES = {'background': 0, 'ET': 1, 'NET': 2, 'CC': 3, 'ED': 4}

# Source label -> pipeline label. Identity unless the label check says otherwise.
LABEL_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}


def find_cases(input_dirs):
    '''
    Every case folder that has all four sequences and a segmentation.
    Prints anything incomplete instead of silently skipping it.
    '''

    complete, incomplete = [], []

    folders = [p for d in input_dirs for p in Path(d).iterdir() if p.is_dir()]

    for case_dir in sorted(folders, key=lambda p: p.name):

        case = case_dir.name
        needed = [case_dir / f"{case}-{m}.nii.gz" for m in MODALITIES + ['seg']]

        if all(p.exists() for p in needed):
            complete.append(case_dir)

        else:
            incomplete.append(case)

    print(f"Complete cases: {len(complete)}")

    if incomplete:
        print(f"Incomplete (skipped): {len(incomplete)}, e.g. {incomplete[:3]}")

    return complete


def label_check(label, totals, outer):
    '''
    Accumulate, for each label value, its voxel count and how many of its
    voxels touch background. Edema is the outer layer of the tumor, so it
    should touch background far more than any other label.
    '''

    background = ndimage.binary_dilation(label == 0)

    for value in np.unique(label):
        if value == 0:
            continue

        voxels = label == value
        totals[int(value)] = totals.get(int(value), 0) + int(voxels.sum())
        outer[int(value)] = outer.get(int(value), 0) + int((voxels & background).sum())


def convert(input_dirs, output_root, dataset_id, dataset_name):
    '''
    Copy images, remap labels, write dataset.json, and print the label check.
    '''

    out_dir = Path(output_root) / f"Dataset{dataset_id}_{dataset_name}"
    images_dir = out_dir / 'imagesTr'
    labels_dir = out_dir / 'labelsTr'
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    cases = find_cases(input_dirs)
    totals, outer = {}, {}

    for i, case_dir in enumerate(cases, 1):
        case = case_dir.name

        for index, modality in enumerate(MODALITIES):
            shutil.copyfile(case_dir / f"{case}-{modality}.nii.gz", images_dir / f"{case}_{index:04d}.nii.gz")

        seg = sitk.ReadImage(str(case_dir / f"{case}-seg.nii.gz"))
        array = sitk.GetArrayFromImage(seg).astype(np.uint8)

        unexpected = set(np.unique(array)) - set(LABEL_MAP)

        if unexpected:
            raise ValueError(f"{case}: unexpected label values {sorted(unexpected)}")

        # Lookup table remap: lookup[old value] = new value
        lookup = np.zeros(256, dtype=np.uint8)

        for old, new in LABEL_MAP.items():
            lookup[old] = new

        remapped = lookup[array]
        label_check(remapped, totals, outer)

        # Keep the original geometry so images and labels stay aligned
        out = sitk.GetImageFromArray(remapped)
        out.CopyInformation(seg)
        sitk.WriteImage(out, str(labels_dir / f"{case}.nii.gz"))

        if i % 25 == 0 or i == len(cases):
            print(f"Converted {i}/{len(cases)}")

    dataset = {
        'channel_names': {str(i): m for i, m in enumerate(MODALITIES)},
        'labels': LABEL_NAMES,
        'numTraining': len(cases),
        'file_ending': '.nii.gz',
    }
    with open(out_dir / 'dataset.json', 'w') as f:
        json.dump(dataset, f, indent=4)

    print("\nLabel check (after remapping)")

    names = {v: k for k, v in LABEL_NAMES.items()}

    for value in sorted(totals):
        print(f"  {value} ({names.get(value, '?')}): {totals[value]:>12,} voxels, "
              f"{outer[value] / max(totals[value], 1):.1%} touch background")

    most_outer = max(outer, key=lambda v: outer[v] / max(totals[v], 1))

    if most_outer != LABEL_NAMES['ED']:
        print(f"\n  WARNING: label {most_outer} is the outermost layer, not ED (4).")
        print(f"  Check the dataset's label definitions and edit LABEL_MAP before training.")

    else:
        print("\n  ED is the outermost layer, as expected.")

    print(f"\nDataset written to {out_dir}")


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description="BraTS-PEDs to nnU-Net raw format")
    parser.add_argument('--input', required=True, nargs='+', help="Folder(s) holding one subfolder per case")
    parser.add_argument('--output', required=True, help="Your nnUNet_raw folder")
    parser.add_argument('--dataset_id', default='202610')
    parser.add_argument('--dataset_name', default='BratsPedsTCIA')
    args = parser.parse_args()

    convert(args.input, args.output, args.dataset_id, args.dataset_name)
