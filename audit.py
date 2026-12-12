"""
Step 3 of the pipeline: the audit certificate.

Thresholding the TV solution at 1/2 gives the set that minimizes the binary energy

    E(S) = Per_W(S) + sum_{x in S} (1/2 - f(x))

(Chambolle 2005, thresholding theorem), where Per_W is the weighted perimeter
using the same differences D as the solver. Writing E(S*) <= E(S0) out gives

    sum_{x in S* xor S0} |f(x) - 1/2|  <=  Per_W(S0) - Per_W(S*)

i.e. the total network evidence the prior overruled is bounded by the
perimeter it removed. Every refined mask is checked against this inequality.
If it fails (e.g. ADMM stopped early) the network mask S0 is kept and the case
is flagged, so the prior can never make a mask worse in its own energy.

A second guarantee: a connected piece of S* that does not touch S0 only adds
perimeter and voxels the network voted against, so removing it always lowers E.
The optimum therefore never invents a new tumor region, and I enforce that
explicitly before checking the certificate.

CSC2529 Computational Imaging
Sebastian Medrea
"""

import numpy as np
from scipy import ndimage

from prior import forward_diff
from utils import CONNECTIVITY, keep_touching


def weighted_perimeter(mask, W):
    '''
    Weighted perimeter Per_W(S) = sum_x W(x) * |D 1_S(x)|_1.
    Uses the same periodic forward differences as the ADMM solver, so the
    audit measures exactly the quantity the prior was minimizing.
    '''

    return float(np.sum(W * np.abs(forward_diff(mask.astype(np.float32))), dtype=np.float64))


def binary_energy(mask, f, W):
    '''
    E(S) = Per_W(S) + sum over S of (1/2 - f).
    The second term rewards including voxels the network believes in (f > 1/2)
    and penalizes including voxels it does not.
    '''

    return weighted_perimeter(mask, W) + float(np.sum(0.5 - f[mask], dtype=np.float64))


def prune_fragments(f, W, s0):
    '''
    Whole-fragment test: keep each connected piece of S0 only if it pays for its boundary.

    Separate pieces share no edges, so the energy E splits into one term per
    piece: E(C) = Per_W(C) - sum over C of (f - 1/2). Keeping exactly the pieces
    with E(C) < 0 (evidence larger than weighted boundary length) is therefore
    the exact minimum of E over every choice of which pieces to keep.
    Unlike TV it never moves a boundary, so it cannot shrink small real
    structures, and E(result) <= E(S0) holds by construction.

    Returns:
        np.ndarray: Pruned mask (a subset of S0)
    '''

    labeled, n = ndimage.label(s0, structure=CONNECTIVITY)
    keep = np.zeros(s0.shape, dtype=bool)

    for index, piece in enumerate(ndimage.find_objects(labeled), start=1):

        # Pad the piece's box by one voxel so its whole boundary is inside
        box = tuple(slice(max(p.start - 1, 0), p.stop + 1) for p in piece)
        mask = labeled[box] == index
        evidence = float(np.sum(f[box][mask] - 0.5, dtype=np.float64))

        if evidence > weighted_perimeter(mask, W[box]):
            keep[box] |= mask

    return keep


def certify(f, W, s0, s_star, tolerance=1e-6):
    '''
    Check a refined mask against the network mask and decide which one to keep.
    All arrays are the region's crop window.

    Args:
        f (np.ndarray): Fused region probability
        W (np.ndarray): TV weights the prior used
        s0 (np.ndarray): Network mask {f > 1/2}
        s_star (np.ndarray): Refined mask {u* > 1/2}
        tolerance (float): Relative slack for float rounding only (sums are float64)

    Returns:
        tuple: (final mask, audit record dict)
    '''

    # Pieces of S* that do not touch S0 can only raise the energy, so drop them
    s_star, removed_pieces = keep_touching(s_star, s0)

    e0 = binary_energy(s0, f, W)
    e_star = binary_energy(s_star, f, W)
    
    certified = e_star <= e0 + tolerance * max(abs(e0), 1.0)

    changed = s_star ^ s0

    record = {
        'energy_s0': e0,
        'energy_refined': e_star,
        'certified': bool(certified),
        'fallback': not certified,
        'new_pieces_removed': removed_pieces,
        'evidence_overruled': float(np.sum(np.abs(f[changed] - 0.5))),
        'perimeter_removed': weighted_perimeter(s0, W) - weighted_perimeter(s_star, W),
        'voxels_added': int(np.count_nonzero(s_star & ~s0)),
        'voxels_removed': int(np.count_nonzero(s0 & ~s_star)),
    }

    final = s_star if certified else s0

    return final, record


def audit_map(f, s0, final):
    '''
    Signed map of what the prior changed, for figures and for a reader to check.
    +|f - 1/2| where a voxel was added, -|f - 1/2| where it was removed, 0 elsewhere.
    The size of each value is how strongly the network disagreed with the change.
    '''

    strength = np.abs(f - 0.5)
    added = final & ~s0
    removed = s0 & ~final

    return np.where(added, strength, 0.0) - np.where(removed, strength, 0.0)
