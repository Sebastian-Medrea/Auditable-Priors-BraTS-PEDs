"""
Shared utility functions for the Auditable Prior segmentation pipeline.

Contains the pieces every step relies on: config loading, reading MRI cases and
network probability maps, converting between tumor labels and nested regions,
cropping, and the evaluation metrics (Dice, NSD, volume, boundary shift).

CSC2529 Computational Imaging
Sebastian Medrea
"""

from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from scipy import ndimage


# Label order follows the BraTS-PEDs dataset.json used to train the networks
LABELS = {'ET': 1, 'NET': 2, 'CC': 3, 'ED': 4}

# The prior solves one binary problem per region in this list.
# NET and ED are not refined directly; they are derived from the nested regions.
REFINED_REGIONS = ['WT', 'TC', 'ET', 'CC']
EVAL_REGIONS = ['WT', 'TC', 'ET', 'NET', 'CC', 'ED']

# 6-connectivity, so neighbors are exactly the voxels the axis-wise TV compares
CONNECTIVITY = ndimage.generate_binary_structure(3, 1)

# How far (in voxels) each conditional map is extended past its parent region,
# so the parent's outline is not an artificial edge for the prior (see extend_outside)
EXTEND_VOXELS = 3


def load_config(config_path="config.yaml"):
    '''
    Load pipeline configuration from YAML file.

    Args:
        config_path (str): Path to config.yaml

    Returns:
        dict: Parsed configuration dictionary
    '''

    config_file = Path(config_path)

    if not config_file.exists():

        raise FileNotFoundError(
            f"Config file not found: {config_path}. "
            f"Copy config.yaml and edit the data paths for your setup."
        )

    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    # Allow ~ in the data paths
    data = config['data']
    data['images_dir'] = str(Path(data['images_dir']).expanduser())
    data['labels_dir'] = str(Path(data['labels_dir']).expanduser())

    for name in data['branches']:
        data['branches'][name] = str(Path(data['branches'][name]).expanduser())

    return config


def read_image(path):
    '''
    Read a NIfTI volume as a float32 array in (Z, Y, X) order.
    SimpleITK uses the same axis order as nnU-Net's saved probabilities,
    which is why I read everything with it instead of nibabel.

    Returns:
        tuple: (array, spacing) with spacing in mm, also in (Z, Y, X) order
    '''

    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)

    # GetSpacing returns (x, y, z), so reverse it to match the array
    spacing = tuple(float(s) for s in reversed(image.GetSpacing()))

    return array, spacing


def branch_files(branch_dir):
    '''
    Find every out-of-fold probability file a network produced.
    nnU-Net writes these to fold_*/validation/ when trained with --npz.

    Returns:
        dict: {case_id: Path to .npz}
    '''

    files = sorted(Path(branch_dir).glob("fold_*/validation/*.npz"))

    return {f.stem: f for f in files}


def discover_cases(config):
    '''
    List the cases that have every input the pipeline needs: all four MRI
    sequences, a ground truth label, and a probability map from every branch.
    Prints what is missing so a broken path is obvious instead of silent.

    Returns:
        list: Sorted case IDs ready for the experiments
    '''

    data = config['data']
    images_dir = Path(data['images_dir'])
    labels_dir = Path(data['labels_dir'])

    per_branch = {name: branch_files(path) for name, path in data['branches'].items()}

    for name, files in per_branch.items():
        print(f"  Branch '{name}': {len(files)} probability maps found")

        if not files:
            print(f"Nothing under {data['branches'][name]}/fold_*/validation/*.npz")
            print(f"Was the network trained with --npz?")

    # A case is usable only if every branch predicted it
    candidates = set.intersection(*(set(f) for f in per_branch.values())) if per_branch else set()

    usable, missing_inputs = [], []

    for case in sorted(candidates):
        images_ok = all(
            (images_dir / f"{case}_{index:04d}.nii.gz").exists()
            for index in data['channels'].values()
        )

        label_ok = (labels_dir / f"{case}.nii.gz").exists()

        if images_ok and label_ok:
            usable.append(case)

        else:
            missing_inputs.append(case)

    print(f"Usable cases: {len(usable)}")

    if missing_inputs:
        print(f"Skipped {len(missing_inputs)} cases with missing images or labels "
              f"(first few: {missing_inputs[:3]})")

    return usable


def load_probabilities(npz_path, expected_shape):
    '''
    Load one network's class probabilities for a case.
    Fails loudly if the shape does not match the image, since a silent axis
    mismatch would make every downstream number meaningless.

    Returns:
        np.ndarray: Probabilities of shape (5, Z, Y, X), float32
    '''

    with np.load(npz_path) as archive:

        # nnU-Net v2 uses 'probabilities'; older exports used 'softmax'
        key = 'probabilities' if 'probabilities' in archive.files else 'softmax'
        probs = np.asarray(archive[key], dtype=np.float32)

    if probs.shape[1:] != tuple(expected_shape):
        raise ValueError(
            f"{npz_path.name}: probability map has spatial shape {probs.shape[1:]} "
            f"but the image is {tuple(expected_shape)}. Check the axis order."
        )

    return probs


def load_case(case, config):
    '''
    Load everything for one case: the four MRI sequences, the ground truth,
    and every branch's probability map.

    Returns:
        dict: keys 'images', 'label', 'spacing', 'probs'
    '''

    data = config['data']
    images = {}

    for name, index in data['channels'].items():
        path = Path(data['images_dir']) / f"{case}_{index:04d}.nii.gz"
        images[name], spacing = read_image(path)

    label, _ = read_image(Path(data['labels_dir']) / f"{case}.nii.gz")
    label = label.astype(np.uint8)

    probs = {}
    for name, branch_dir in data['branches'].items():
        npz_path = Path(branch_dir).glob(f"fold_*/validation/{case}.npz")
        probs[name] = load_probabilities(next(npz_path), label.shape)

    return {'images': images, 'label': label, 'spacing': spacing, 'probs': probs}


def conditional(child, parent, gate):
    '''
    P(child | parent) = P(child) / P(parent), set to 0 outside the gate.
    The gate keeps the ratio from exploding far from the tumor, where both
    probabilities are tiny and their ratio is meaningless.
    '''

    out = np.zeros_like(child)
    np.divide(child, parent, out=out, where=gate & (parent > 1e-6))

    return extend_outside(out, gate)


def extend_outside(values, gate, width=EXTEND_VOXELS):
    '''
    Copy each voxel's nearest value from inside the gate into a thin band just
    outside it.

    Without this, a conditional map like P(core | tumor) drops to 0 along the
    whole tumor outline. TV treats that drop as a real edge and shaves the core
    inward, and the shaved rim turns into false edema. With the nearest inside
    value copied outward, the map only has edges where the network actually
    changes its mind. Final masks are still cut back to the parent region, so
    the band never ends up in a label map.
    '''

    if not gate.any():
        return values

    band = ndimage.binary_dilation(gate, structure=CONNECTIVITY, iterations=width) & ~gate
    window = bounding_box(gate | band, 1)

    # For every voxel, the index of the nearest gate voxel (inside the crop only)
    _, nearest = ndimage.distance_transform_edt(~gate[window], return_indices=True)
    filled = values[window][tuple(nearest)]

    out = values.copy()
    out[window] = np.where(band[window], filled, values[window])

    return out


def region_probabilities(probs):
    '''
    Turn per-class probabilities into one yes/no probability map per nested region.

    The regions are nested (ET, CC inside TC inside WT), so each map is the
    probability of a region GIVEN its parent:
        WT: P(tumor)                         = 1 - p_background
        TC: P(core | tumor)                  = p_TC / p_WT
        ET: P(enhancing | core)              = p_ET / p_TC
        CC: P(cyst | core)                   = p_CC / p_TC

    Why conditional: thresholding the plain P(TC) at 1/2 inside a voxel with
    P(WT) = 0.6 would need P(TC | WT) > 0.83 to call it core, so uncertain
    tumor voxels default to edema and every tumor gets a fake edema rim.
    Thresholding P(TC | WT) at 1/2 is the same core-vs-edema decision argmax makes.
    Each child map is also extended a few voxels past its parent (extend_outside).

    Args:
        probs (np.ndarray): (5, Z, Y, X) with order background, ET, NET, CC, ED

    Returns:
        dict: {'WT', 'TC', 'ET', 'CC'} -> (Z, Y, X) probability maps
    '''

    p_wt = 1.0 - probs[0]
    p_tc = probs[1] + probs[2] + probs[3]

    # A child is only defined inside the parent the network actually predicts
    tumor = p_wt > 0.5
    core = tumor & (p_tc > 0.5 * p_wt)

    return {
        'WT': p_wt,
        'TC': conditional(p_tc, p_wt, tumor),
        'ET': conditional(probs[1], p_tc, core),
        'CC': conditional(probs[3], p_tc, core),
    }


def labels_to_regions(label):
    '''
    Split a label map into the six evaluated regions.
    TC = ET + NET + CC, and WT = TC + ED, as defined by BraTS-PEDs.
    '''

    et = label == LABELS['ET']
    net = label == LABELS['NET']
    cc = label == LABELS['CC']
    ed = label == LABELS['ED']

    return {
        'WT': et | net | cc | ed,
        'TC': et | net | cc,
        'ET': et,
        'NET': net,
        'CC': cc,
        'ED': ed,
    }


def regions_to_labels(masks):
    '''
    Rebuild a valid label map from the four refined region masks, top-down.
    The masks are conditional (see region_probabilities), so each one only
    counts inside its parent: core inside tumor, ET and CC inside core.
    ET wins any ET/CC overlap since enhancement is the more specific finding.

    Args:
        masks (dict): Binary masks for 'WT', 'TC', 'ET', 'CC'

    Returns:
        np.ndarray: uint8 label map
    '''

    wt = masks['WT']
    tc = wt & masks['TC']
    et = tc & masks['ET']
    cc = tc & masks['CC'] & ~et

    label = np.zeros(wt.shape, dtype=np.uint8)
    label[wt] = LABELS['ED']
    label[tc] = LABELS['NET']
    label[cc] = LABELS['CC']
    label[et] = LABELS['ET']

    return label


def bounding_box(mask, margin=0):
    '''
    Slices covering the non-zero part of a mask, padded by a margin.
    Clipped to the volume, so it is always safe to index with.

    Returns:
        tuple: One slice per axis, or None if the mask is empty
    '''

    if not mask.any():
        return None

    slices = []

    for axis in range(mask.ndim):
        other_axes = tuple(a for a in range(mask.ndim) if a != axis)
        present = np.flatnonzero(mask.any(axis=other_axes))
        start = max(present[0] - margin, 0)
        stop = min(present[-1] + margin + 1, mask.shape[axis])
        slices.append(slice(start, stop))

    return tuple(slices)


def surface(mask):
    '''
    The outer layer of voxels of a binary mask.
    '''

    if not mask.any():
        return np.zeros_like(mask)

    eroded = ndimage.binary_erosion(mask, structure=CONNECTIVITY, border_value=0)

    return mask & ~eroded


def dice_counts(pred, gt):
    '''
    True positive, false positive and false negative voxel counts.
    I keep the raw counts rather than a Dice score so the analysis can compute
    both per-case Dice and the global (pooled) Dice the challenge reports.

    Returns:
        tuple: (tp, fp, fn)
    '''

    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))

    return tp, fp, fn


def dice_score(tp, fp, fn):
    '''
    Dice from counts. Both masks empty counts as a perfect 1, as in BraTS.
    Works on single numbers or whole arrays of counts.
    '''

    tp, fp, fn = (np.asarray(x, dtype=np.float64) for x in (tp, fp, fn))
    denominator = 2 * tp + fp + fn

    return np.where(denominator == 0, 1.0, 2 * tp / np.maximum(denominator, 1))


def surface_counts(pred, gt, spacing, tolerance):
    '''
    Counts for the normalized surface distance (NSD, or surface Dice).
    NSD is the fraction of both surfaces lying within the tolerance of the
    other surface. Returned as (hits, total) so it can be pooled across cases.

    Args:
        pred (np.ndarray): Predicted binary mask
        gt (np.ndarray): Ground truth binary mask
        spacing (tuple): Voxel size in mm, (Z, Y, X)
        tolerance (float): Distance in mm counted as agreement

    Returns:
        tuple: (hits, total); NSD = hits / total
    '''

    if not pred.any() and not gt.any():
        return 0, 0

    if not pred.any() or not gt.any():
        return 0, int(surface(pred).sum() + surface(gt).sum())

    # Crop to where the masks are, which makes the distance transforms far cheaper.
    # Nothing outside the box can change the answer since both masks are empty there.
    margin = int(np.ceil(tolerance / min(spacing))) + 2
    window = bounding_box(pred | gt, margin)
    pred_surface = surface(pred[window])
    gt_surface = surface(gt[window])

    dist_to_gt = ndimage.distance_transform_edt(~gt_surface, sampling=spacing)
    dist_to_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)

    hits = np.count_nonzero(dist_to_gt[pred_surface] <= tolerance) \
        + np.count_nonzero(dist_to_pred[gt_surface] <= tolerance)
    total = np.count_nonzero(pred_surface) + np.count_nonzero(gt_surface)

    return int(hits), int(total)


def boundary_shift(pred, gt, spacing, cap_mm=20.0):
    '''
    How far the predicted boundary sits from each true boundary voxel.
    Positive means the prediction lies inside the true boundary (the tumor
    was shrunk), negative means it extends past it. Zero for a perfect match.

    This is what tests whether plain TV pulls boundaries inward on gradual
    margins, so the sign matters more than the magnitude. Shifts are capped
    at cap_mm so one missed region cannot dominate an average.

    Returns:
        tuple: (index arrays of the true boundary voxels in the full volume,
                shift in mm at each of them), or (None, None) if there is no
                true boundary
    '''

    if not gt.any():
        return None, None

    # A completely missed region counts as the largest possible inward shift
    if not pred.any():
        coords = np.nonzero(surface(gt))
        return coords, np.full(len(coords[0]), cap_mm, dtype=np.float32)

    # Same cropping idea as surface_counts: everything that matters is near the masks
    margin = int(np.ceil(cap_mm / min(spacing))) + 2
    window = bounding_box(pred | gt, margin)
    pred, gt = pred[window], gt[window]

    gt_boundary = surface(gt)
    outside = ndimage.distance_transform_edt(~pred, sampling=spacing)
    inside = ndimage.distance_transform_edt(pred, sampling=spacing)

    # Voxel centers sit half a voxel from the real surface, so subtracting one
    # voxel makes a prediction identical to the ground truth score exactly 0
    shift = np.where(pred, min(spacing) - inside, outside)
    shift = np.clip(shift[gt_boundary], -cap_mm, cap_mm)

    coords = tuple(idx + w.start for idx, w in zip(np.nonzero(gt_boundary), window))

    return coords, shift


def volume_ml(mask, spacing):
    '''
    Volume of a binary mask in milliliters (1 mL = 1000 mm^3).
    '''

    return float(np.count_nonzero(mask)) * float(np.prod(spacing)) / 1000.0


def keep_touching(mask, other):
    '''
    Keep only the connected regions of mask that share a voxel with other.

    Returns:
        tuple: (kept mask, number of regions dropped)
    '''

    labeled, n = ndimage.label(mask, structure=CONNECTIVITY)

    if n == 0:
        return mask, 0

    touches = ndimage.maximum(other, labeled, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = np.asarray(touches) > 0

    return keep[labeled], int(n - keep[1:].sum())


def component_errors(pred, gt):
    '''
    Count whole regions the prediction gets wrong, which Dice barely notices.
    A false piece is a connected region of the prediction that touches no
    ground truth; a missed piece is a ground truth region the prediction
    never touches. This is how invented or deleted tumor regions show up.

    Returns:
        tuple: (false pieces, missed pieces)
    '''

    return keep_touching(pred, gt)[1], keep_touching(gt, pred)[1]


def remove_small_components(mask, min_voxels):
    '''
    Drop connected regions smaller than min_voxels.
    Used by the 2023 baseline, which cleaned up its masks this way.
    '''

    if min_voxels <= 0 or not mask.any():
        return mask

    labeled, n = ndimage.label(mask, structure=CONNECTIVITY)
    sizes = ndimage.sum(mask, labeled, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = np.asarray(sizes) >= min_voxels

    return keep[labeled]


def case_folds(metrics_csv):
    '''
    Which outer fold each case was held out in, read back from metrics.csv.

    Returns:
        dict: {case_id: fold}
    '''

    metrics = pd.read_csv(metrics_csv)
    folds = {}
    
    for case, fold in zip(metrics['case'], metrics['fold']):
        folds[case] = int(fold)

    return folds
