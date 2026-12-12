"""
Step 1 of the pipeline: fusing the networks' probability maps, plus the
fusion baselines it is compared against.

Proposed (learned log-linear fusion, fitted per tumor class k):

    p(k | x)  proportional to  exp( beta_k + sum_b omega_{b,k} * log p_b(k | x) )

With omega = 1/B and beta = 0 this is the normalized geometric mean of the
branches. This is not the arithmetic mean our challenge submission used,
which is why the arithmetic mean is kept as its own baseline.

Baselines:
    mean      arithmetic mean of the branches (our submitted method)
    labelwise per-region branch weight, threshold and small-component removal,
              tuned by cross-validation (the 2023 BraTS-PEDs approach)

CSC2529 Computational Imaging
Sebastian Medrea
"""

import itertools
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from utils import (REFINED_REGIONS, bounding_box, dice_counts,
                   region_probabilities, remove_small_components)


EPS = 1e-6


def mean_fusion(prob_list):
    '''
    Arithmetic mean of the branch probabilities, as in the challenge submission.
    '''

    return sum(prob_list) / len(prob_list)


def loglinear_fusion(prob_list, omega, beta):
    '''
    Fuse branches with learned per-class weights.

    Args:
        prob_list (list): B arrays of shape (K, Z, Y, X)
        omega (np.ndarray): (B, K) non-negative branch weights per class
        beta (np.ndarray): (K,) class offsets

    Returns:
        np.ndarray: (K, Z, Y, X) fused probabilities
    '''

    shape = (-1,) + (1,) * (prob_list[0].ndim - 1)
    logits = beta.reshape(shape).astype(np.float32)

    for b, probs in enumerate(prob_list):
        logits = logits + omega[b].reshape(shape) * np.log(probs + EPS)

    # Softmax over classes, shifted by the max for numerical stability
    logits = logits - logits.max(axis=0, keepdims=True)
    fused = np.exp(logits)

    return (fused / fused.sum(axis=0, keepdims=True)).astype(np.float32)


def sample_voxels(prob_list, label, head, rng, n_tumor=5000, n_background=1000, margin=5):
    '''
    Draw training voxels for the fusion weights from one case.

    Most of the head is confidently background for every network, so sampling
    it uniformly would teach the fusion almost nothing. Instead most samples
    come from a band around the tumor (true or predicted, dilated by margin
    voxels) where the networks actually disagree, plus a few from elsewhere.

    Returns:
        tuple: (log probabilities (N, B, K), true class (N,))
    '''

    predicted = mean_fusion(prob_list)[0] < 0.5
    band = ndimage.binary_dilation((label > 0) | predicted, iterations=margin)

    picks = []

    for region, n in ((band, n_tumor), (head & ~band, n_background)):
        index = np.flatnonzero(region)

        if len(index):
            picks.append(rng.choice(index, size=min(n, len(index)), replace=False))

    index = np.concatenate(picks)

    log_probs = np.stack([
        np.log(p.reshape(p.shape[0], -1)[:, index].T + EPS) for p in prob_list
    ], axis=1)

    return log_probs.astype(np.float32), label.reshape(-1)[index].astype(np.int64)


def fit_loglinear(log_probs, labels, l2=1e-3):
    '''
    Fit omega and beta by minimizing the cross-entropy on sampled voxels.

    The loss is convex in (omega, beta), so L-BFGS-B finds the global minimum.
    omega is kept non-negative so a branch can be ignored but never inverted,
    and a small L2 penalty pulls omega towards the geometric mean (1/B) when
    the data cannot tell the branches apart. beta_0 is fixed at 0 because
    adding a constant to every beta_k does not change the softmax.

    Args:
        log_probs (np.ndarray): (N, B, K) log branch probabilities
        labels (np.ndarray): (N,) true class of each voxel
        l2 (float): Strength of the pull towards 1/B

    Returns:
        tuple: (omega (B, K), beta (K,), final loss)
    '''

    n, n_branches, n_classes = log_probs.shape
    target = np.eye(n_classes)[labels]
    prior = 1.0 / n_branches

    def loss_and_grad(params):

        omega = params[:n_branches * n_classes].reshape(n_branches, n_classes)
        beta = params[n_branches * n_classes:]

        logits = beta + np.einsum('nbk,bk->nk', log_probs, omega)
        logits -= logits.max(axis=1, keepdims=True)
        log_q = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))

        loss = -np.mean(np.sum(target * log_q, axis=1)) + l2 * np.sum((omega - prior) ** 2)

        # d(loss)/d(logits) for softmax cross-entropy is (q - target) / N
        residual = (np.exp(log_q) - target) / n
        grad_omega = np.einsum('nbk,nk->bk', log_probs, residual) + 2 * l2 * (omega - prior)
        grad_beta = residual.sum(axis=0)

        return loss, np.concatenate([grad_omega.ravel(), grad_beta])

    start = np.concatenate([np.full(n_branches * n_classes, prior), np.zeros(n_classes)])
    bounds = [(0, None)] * (n_branches * n_classes) + [(0, 0)] + [(None, None)] * (n_classes - 1)

    result = minimize(loss_and_grad, start, jac=True, method='L-BFGS-B', bounds=bounds)

    omega = result.x[:n_branches * n_classes].reshape(n_branches, n_classes)
    beta = result.x[n_branches * n_classes:]

    return omega, beta, float(result.fun)


def labelwise_grid(config):
    '''
    All (branch weight, threshold, minimum component size) combinations the
    2023-style baseline searches over, as a list of tuples.
    '''

    grid = config['baselines']['labelwise']

    return list(itertools.product(grid['weights'], grid['thresholds'], grid['min_voxels']))


def labelwise_regions(prob_a, prob_b, weight):
    '''
    Blend the two branches' class probabilities with one weight, then turn the
    blend into region maps with the same conditional decoding as every other
    configuration, so the baseline is compared on equal terms.
    '''

    return region_probabilities(weight * prob_a + (1.0 - weight) * prob_b)


def labelwise_mask(region_map, threshold, min_voxels):
    '''
    The 2023-style rule for one region: threshold the blended region map with
    a region-specific threshold, then remove small disconnected pieces.
    '''

    return remove_small_components(region_map > threshold, min_voxels)


def labelwise_scan(prob_list, gt_regions, grid):
    '''
    Score every grid setting of the 2023 baseline on one case.
    The scores do not depend on the fold, so this is done once per case and
    each fold then picks the best setting using only its training cases.
    Only works for two branches, which is what our ensemble has.

    Returns:
        np.ndarray: (regions, settings, 3) holding tp, fp, fn
    '''

    if len(prob_list) != 2:
        raise ValueError("The label-wise baseline is written for exactly two branches.")

    counts = np.zeros((len(REFINED_REGIONS), len(grid), 3), dtype=np.int64)
    lowest = min(t for _, t, _ in grid)

    # One blend per branch weight; every threshold and piece size reuses it
    for weight in sorted({w for w, _, _ in grid}):
        regions = labelwise_regions(prob_list[0], prob_list[1], weight)

        for i, region in enumerate(REFINED_REGIONS):
            gt = gt_regions[region]

            # Nothing outside this box can pass any threshold, so crop to save time.
            # The box always contains the whole ground truth, so no voxels are missed.
            window = bounding_box(gt | (regions[region] > lowest), 2)

            if window is None:
                continue

            for j, (w, threshold, min_voxels) in enumerate(grid):
                
                if w == weight:
                    mask = labelwise_mask(regions[region][window], threshold, min_voxels)
                    counts[i, j] = dice_counts(mask, gt[window])

    return counts
