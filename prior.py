"""
Step 2 of the pipeline: the anatomy-guided weighted total variation prior.

For each tumor region r, the fused probability map f is refined by solving

    u* = argmin_u  1/2 * sum_x (u(x) - f(x))^2  +  sum_x W(x) * |D u(x)|_1

where D is the forward difference along each axis and W = lambda * g * h:
    g  edge indicator, small where the MRI has a strong edge (do not smooth across it)
    h  margin weight, small where the edge is gradual (do not pull the boundary in)

The refined mask is S* = {u* > 1/2}. The problem is solved with ADMM, where
the u-update is a single FFT solve because D^T D is diagonal in Fourier space
on a periodic grid.

CSC2529 Computational Imaging
Sebastian Medrea

Inputs:
    - Fused region probability map f
    - The MRI sequence that best shows that region's boundary

Outputs:
    - Refined probability u*, refined mask S*, and the weight maps g, h, W
"""

import numpy as np
from scipy import ndimage, fft



def gradient_magnitude(image, spacing, sigma_mm):
    '''
    Gradient magnitude of the image after Gaussian smoothing, in intensity per mm.
    The smoothing width is given in mm and converted per axis so it also works
    on anisotropic voxels.
    '''

    sigma_voxels = [sigma_mm / s for s in spacing]
    smoothed = ndimage.gaussian_filter(image, sigma=sigma_voxels, mode='nearest')
    gradients = np.gradient(smoothed, *spacing)

    return np.sqrt(sum(g ** 2 for g in gradients))


def edge_indicator(image, spacing, sigma_mm=1.0, percentile=80):
    '''
    Perona-Malik style edge stopping function g = 1 / (1 + |grad I|^2 / c^2).
    g is close to 1 in flat regions and drops towards 0 on strong edges.

    c is set from the image itself (a percentile of the gradient magnitude
    inside the head), which makes g independent of the MRI intensity scale.
    '''

    magnitude = gradient_magnitude(image, spacing, sigma_mm)

    # Only the head counts when picking c; the zero background would drag it down
    head = image != 0
    c = np.percentile(magnitude[head], percentile) if head.any() else 1.0

    # Floor c relative to the intensity range so a flat image does not divide by ~0
    c = max(c, 1e-3 * float(np.abs(image).max()), 1e-6)

    return 1.0 / (1.0 + (magnitude / c) ** 2)


def edge_scale_map(image, spacing, scales_mm):
    '''
    Estimate how sharp the edge is at every voxel (Lindeberg scale selection).

    For a step edge blurred by a Gaussian of width s0, the normalized response
    sigma^(1/2) * |grad(G_sigma * I)| peaks exactly at sigma = s0. So the scale
    of the peak, sigma*, tells me the blur width of the local edge in mm:
    a small sigma* is a sharp margin, a large one is a gradual margin.

    The peak is refined with a parabola through the three samples around it
    (in log sigma), which gives sub-grid accuracy for little extra cost.

    Returns:
        np.ndarray: sigma* in mm, same shape as the image
    '''

    scales = np.asarray(scales_mm, dtype=np.float64)

    responses = np.stack([
        np.sqrt(s) * gradient_magnitude(image, spacing, s) for s in scales
    ])

    best = np.argmax(responses, axis=0)

    # Parabolic refinement only where the peak has a neighbor on each side
    inner = np.clip(best, 1, len(scales) - 2)
    left = np.take_along_axis(responses, (inner - 1)[None], axis=0)[0]
    center = np.take_along_axis(responses, inner[None], axis=0)[0]
    right = np.take_along_axis(responses, (inner + 1)[None], axis=0)[0]

    curvature = left - 2 * center + right
    offset = np.where(curvature < 0, 0.5 * (left - right) / np.minimum(curvature, -1e-12), 0.0)
    offset = np.clip(offset, -0.5, 0.5)

    log_scales = np.log(scales)
    step = np.interp(inner + offset, np.arange(len(scales)), log_scales)
    refined = np.exp(step)

    # At the ends of the scale range there is no peak to refine
    at_edge = (best == 0) | (best == len(scales) - 1)

    return np.where(at_edge, scales[best], refined).astype(np.float32)


def margin_weight(sigma_star, sharp_mm=1.5, gradual_mm=3.0, floor=0.2):
    '''
    Map the edge scale to a weight h in [floor, 1].
    h = 1 for sharp margins (sigma* <= sharp_mm), h = floor for gradual margins
    (sigma* >= gradual_mm), and linear in between.

    Plain TV moves the 1/2 level set inward by roughly lambda * curvature / |grad f|.
    On gradual margins |grad f| is small, so the shift is large; lowering the
    weight there is what stops the boundary from being pulled in.
    '''

    t = np.clip((sigma_star - sharp_mm) / (gradual_mm - sharp_mm), 0.0, 1.0)

    return (1.0 - t * (1.0 - floor)).astype(np.float32)


def weight_maps(image, spacing, window, prior_config):
    '''
    Compute the image-driven maps g, sigma* and h for one region's crop.
    These depend only on the MRI, not on lambda or the fusion, so they are
    computed once per case and region and reused for every configuration.

    The filters run on a wider window and are trimmed back, so the Gaussian
    smoothing is not affected by the crop edge.

    Returns:
        dict: 'g', 'h', 'sigma_star', 'presence', each the shape of the window
    '''

    filter_margin = int(np.ceil(3 * max(prior_config['scales_mm']) / min(spacing)))

    outer = tuple(
        slice(max(w.start - filter_margin, 0), min(w.stop + filter_margin, n))
        for w, n in zip(window, image.shape)
    )

    inner = tuple(slice(w.start - o.start, w.stop - o.start) for w, o in zip(window, outer))
    crop = image[outer]

    g = edge_indicator(crop, spacing, prior_config['edge_sigma_mm'], prior_config['edge_percentile'])
    sigma_star = edge_scale_map(crop, spacing, prior_config['scales_mm'])
    h_edge = margin_weight(sigma_star, prior_config['sharp_mm'], prior_config['gradual_mm'],
                           prior_config['h_floor'])

    # In flat regions there is no edge, so sigma* just sits at the largest scale
    # and would wrongly read as "gradual". Edge presence is measured at a coarse
    # scale so gradual margins still count as edges, and h only acts where one exists.
    presence = 1.0 - edge_indicator(crop, spacing, prior_config['presence_sigma_mm'],
                                    prior_config['edge_percentile'])
    
    h = 1.0 - presence * (1.0 - h_edge)

    # sigma* is noisy, so smooth h a little before using it
    h = ndimage.gaussian_filter(h, sigma=1.0)

    return {
        'g': g[inner].astype(np.float32),
        'h': h[inner].astype(np.float32),
        'sigma_star': sigma_star[inner],
        'presence': presence[inner].astype(np.float32),
    }


def tv_weights(maps, lam, variant):
    '''
    Build the TV weight map W for one of the three prior variants.
        'tv'           W = lambda              (plain TV, the ablation baseline)
        'tv_edge'      W = lambda * g          (edge-aware, no margin term)
        'tv_adaptive'  W = lambda * g * h      (the proposed prior)
    '''

    if variant == 'tv':
        return np.full(maps['g'].shape, lam, dtype=np.float32)

    if variant == 'tv_edge':
        return lam * maps['g']

    if variant == 'tv_adaptive':
        return lam * maps['g'] * maps['h']

    raise ValueError(f"Unknown prior variant: {variant}")


def forward_diff(u):
    '''
    Forward differences along every axis with periodic boundaries.
    D_a u(x) = u(x + e_a) - u(x). Output shape (ndim, *u.shape).
    '''

    return np.stack([np.roll(u, -1, axis=a) - u for a in range(u.ndim)])


def adjoint_diff(v):
    '''
    The adjoint D^T of forward_diff, so that <D u, v> = <u, D^T v>.
    '''

    return sum(np.roll(v[a], 1, axis=a) - v[a] for a in range(v.shape[0]))


def laplacian_eigenvalues(shape):
    '''
    Eigenvalues of D^T D on a periodic grid, laid out to match rfftn.
    Along each axis they are 2 - 2 cos(2 pi k / N).
    '''

    eig = np.zeros([*shape[:-1], shape[-1] // 2 + 1], dtype=np.float32)

    for axis, n in enumerate(shape):

        # rfftn only stores the non-negative frequencies of the last axis
        k = np.arange(n // 2 + 1) if axis == len(shape) - 1 else np.arange(n)
        values = (2 - 2 * np.cos(2 * np.pi * k / n)).astype(np.float32)

        view = [1] * len(shape)
        view[axis] = len(values)
        eig = eig + values.reshape(view)

    return eig


def weighted_tv_admm(f, W, rho=1.0, max_iters=300, tol=1e-3, workers=1):
    '''
    Solve the weighted anisotropic TV problem with scaled ADMM.

    Split z = D u and alternate:
        u = (I + rho D^T D)^-1 (f + rho D^T (z - y))    one FFT solve
        z = soft_threshold(D u + y, W / rho)            per voxel, this is where W acts
        y = y + D u - z                                 dual update

    Stops when the primal and dual residuals both fall below tol. rho is
    doubled or halved when one residual is much bigger than the other.

    Args:
        f (np.ndarray): Region probability map in [0, 1]
        W (np.ndarray): Per-voxel TV weight, same shape as f
        rho (float): ADMM penalty parameter
        max_iters (int): Iteration cap
        tol (float): Residual tolerance
        workers (int): Threads for the FFT

    Returns:
        np.ndarray: The refined map u
    '''

    f = f.astype(np.float32)
    W = W.astype(np.float32)
    eig = laplacian_eigenvalues(f.shape)

    u = f.copy()
    z = forward_diff(u)
    y = np.zeros_like(z)
    scale = np.sqrt(z.size)

    for _ in range(max_iters):

        # u-step: least squares, diagonal in Fourier space
        rhs = f + rho * adjoint_diff(z - y)
        u = fft.irfftn(fft.rfftn(rhs, workers=workers) / (1.0 + rho * eig),
                       s=f.shape, workers=workers).astype(np.float32)

        # z-step: shrink each difference by W / rho, small jumps go to zero
        Du = forward_diff(u)
        v = Du + y
        z_old = z
        z = np.sign(v) * np.maximum(np.abs(v) - W / rho, 0.0)

        # dual update
        y = y + Du - z

        primal = np.linalg.norm(Du - z) / scale
        dual = rho * np.linalg.norm(adjoint_diff(z - z_old)) / scale

        if primal < tol and dual < tol:
            break

        # Keep the two residuals balanced (Boyd et al. 2011, Sec. 3.4.1)
        if primal > 10 * dual:
            rho, y = rho * 2.0, y / 2.0
            
        elif dual > 10 * primal:
            rho, y = rho / 2.0, y * 2.0

    return u


def refine_region(f, W, window, solver_config):
    '''
    Run the TV prior on one region inside its crop window.
    Solving on the full 240 x 240 x 155 volume would spend most of the time on
    empty background, and the periodic FFT boundary is harmless because the
    probability is near 0 at the edge of the crop.

    Args:
        f (np.ndarray): Full-volume region probability
        W (np.ndarray): TV weights for the window (from tv_weights)
        window (tuple): Crop slices around the region (utils.bounding_box)
        solver_config (dict): The 'solver' section of config.yaml

    Returns:
        np.ndarray: Full-volume refined mask S* = {u* > 1/2}
    '''

    u = weighted_tv_admm(
        f[window], W,
        rho=solver_config['rho'],
        max_iters=solver_config['max_iters'],
        tol=solver_config['tol'],
        workers=solver_config['fft_workers'],
    )

    mask = np.zeros(f.shape, dtype=bool)
    mask[window] = u > 0.5

    return mask
