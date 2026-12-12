"""
Cross-validated comparison of the proposed pipeline against the baselines.

Every learned choice (fusion weights, best single branch, the 2023 baseline's
settings, and lambda for each prior) is fitted on four folds and tested on the
fifth, so no test case ever influences its own result.

CSC2529 Computational Imaging
Sebastian Medrea

Configurations (each one adds or removes a single piece):
    single_best           best single network, argmax
    mean_argmax           arithmetic mean + argmax (our challenge submission)
    labelwise_2023        per-region weight, threshold, small-piece removal [Capellan-Martin 2024]
    mean_threshold        arithmetic mean + region threshold at 1/2 (isolates argmax vs threshold)
    learned               Step 1 only: learned log-linear fusion
    learned_tv            Step 1 + plain TV
    learned_tv_edge       Step 1 + edge-weighted TV (g, no h)
    learned_tv_adaptive   Step 1 + full prior (g and h), the proposed method
    mean_tv_adaptive      Step 2 alone on the arithmetic mean
    learned_prune         Whole-fragment test: keep or delete whole predicted pieces
                          by the certificate energy, no TV

Outputs (results_dir):
    - metrics.csv     per case, configuration and region: Dice/NSD counts, volumes, piece errors
    - boundary.csv    per case, configuration, region and margin type: boundary shift
    - audit.csv       per case, prior configuration and region: certificate record
    - tuning.csv      lambda search scores on training cases
    - fold_params.json  everything fitted in each fold
"""

import json
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

import audit
import fusion
import prior
import utils
from utils import EVAL_REGIONS, REFINED_REGIONS


CONFIGS = [
    'single_best', 'mean_argmax', 'labelwise_2023', 'mean_threshold', 'learned',
    'learned_tv', 'learned_tv_edge', 'learned_tv_adaptive', 'mean_tv_adaptive',
]

# Prior configurations as (which fusion feeds the prior, which TV variant).
# 'prune' is the whole-fragment test: same weights, but whole pieces only.
TV_CONFIGS = {
    'learned_tv': ('learned', 'tv'),
    'learned_tv_edge': ('learned', 'tv_edge'),
    'learned_tv_adaptive': ('learned', 'tv_adaptive'),
    'mean_tv_adaptive': ('mean', 'tv_adaptive'),
    'learned_prune': ('learned', 'prune'),
}

PROPOSED = 'learned_tv_adaptive'


def assign_folds(cases, n_folds, seed):
    '''
    Patient-level fold assignment. Case IDs look like BraTS-PED-00001-000,
    where the last part is the scan, so all scans of a patient share a fold.

    Returns:
        dict: {case_id: fold}
    '''

    patients = sorted({case.rsplit('-', 1)[0] for case in cases})
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)

    patient_fold = {p: i % n_folds for i, p in enumerate(patients)}

    return {case: patient_fold[case.rsplit('-', 1)[0]] for case in cases}


def run_parallel(function, jobs, n_jobs, label):
    '''
    Run function(*job) for every job, in parallel when n_jobs > 1.
    Serial mode is kept because it gives readable tracebacks when debugging.
    '''

    print(f"\n{label}: {len(jobs)} jobs on {n_jobs} workers")

    results = []

    if n_jobs <= 1:
        for i, job in enumerate(jobs, 1):

            results.append(function(*job))
            print(f"  {i}/{len(jobs)} done")

        return results

    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futures = [pool.submit(function, *job) for job in jobs]

        for i, future in enumerate(as_completed(futures), 1):
            results.append(future.result())

            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done")

    return results


def scan_case(case, config):
    '''
    Fold-independent work for one case, cached to disk:
    fusion training samples, each branch's region counts (for picking the
    best single network), and the 2023 baseline's scores over its grid.
    '''

    cache = Path(config['output']['cache_dir']) / 'scan' / f"{case}.npz"

    if cache.exists():
        return case

    data = utils.load_case(case, config)
    prob_list = list(data['probs'].values())
    gt = utils.labels_to_regions(data['label'])

    # Seeded from the case name so the samples are identical on every run
    rng = np.random.default_rng(zlib.crc32(case.encode()))
    head = np.any([image != 0 for image in data['images'].values()], axis=0)

    log_probs, labels = fusion.sample_voxels(
        prob_list, data['label'], head, rng,
        config['fusion']['samples_tumor'], config['fusion']['samples_background'],
        config['fusion']['band_margin_voxels'],
    )

    branch_counts = np.zeros((len(prob_list), len(EVAL_REGIONS), 3), dtype=np.int64)

    for b, probs in enumerate(prob_list):
        regions = utils.labels_to_regions(np.argmax(probs, axis=0).astype(np.uint8))

        for i, region in enumerate(EVAL_REGIONS):
            branch_counts[b, i] = utils.dice_counts(regions[region], gt[region])

    labelwise_counts = fusion.labelwise_scan(prob_list, gt, fusion.labelwise_grid(config))

    cache.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(cache, log_probs=log_probs, labels=labels,
                        branch_counts=branch_counts, labelwise_counts=labelwise_counts)

    return case


def fit_fold(fold, train_cases, config):
    '''
    Fit everything that does not need the prior, using training cases only:
    the fusion weights, the best single branch, and the 2023 baseline settings.
    '''

    cache_dir = Path(config['output']['cache_dir']) / 'scan'
    scans = [np.load(cache_dir / f"{case}.npz") for case in train_cases]

    log_probs = np.concatenate([s['log_probs'] for s in scans])
    labels = np.concatenate([s['labels'] for s in scans])
    omega, beta, loss = fusion.fit_loglinear(log_probs, labels, config['fusion']['l2'])

    # Mean per-case Dice over all six regions decides the best single branch
    # (counts are cases x branches x regions x [tp, fp, fn])
    counts = np.stack([s['branch_counts'] for s in scans])
    branch_dice = utils.dice_score(counts[..., 0], counts[..., 1], counts[..., 2])
    best_branch = int(np.argmax(branch_dice.mean(axis=(0, 2))))

    # The 2023 baseline picks its setting per region by mean per-case Dice
    # (counts are cases x regions x settings x [tp, fp, fn])
    grid = fusion.labelwise_grid(config)
    counts = np.stack([s['labelwise_counts'] for s in scans])
    labelwise_dice = utils.dice_score(counts[..., 0], counts[..., 1], counts[..., 2])
    best_setting = np.argmax(labelwise_dice.mean(axis=0), axis=1)
    labelwise = {region: grid[best_setting[i]] for i, region in enumerate(REFINED_REGIONS)}

    # A branch with mean Dice near 0 almost always means flipped axes in the .npz files
    branch_means = ", ".join(f"{d:.3f}" for d in branch_dice.mean(axis=(0, 2)))

    print(f"  Fold {fold}: {len(train_cases)} training cases, fusion loss {loss:.4f}, "
          f"branch mean Dice [{branch_means}], best = {list(config['data']['branches'])[best_branch]}")

    return {'fold': fold, 'omega': omega, 'beta': beta, 'best_branch': best_branch,
            'labelwise': labelwise, 'lambdas': {}}


def prepare_case(case, params, config):
    '''
    Load a case and compute everything the configurations share: both fusions,
    the region probabilities, and for each refined region its crop window and
    the image-driven weight maps (g, h, sigma*).
    '''

    data = utils.load_case(case, config)
    prob_list = list(data['probs'].values())

    mean_probs = fusion.mean_fusion(prob_list)
    learned_probs = fusion.loglinear_fusion(prob_list, params['omega'], params['beta'])

    regions = {
        'mean': utils.region_probabilities(mean_probs),
        'learned': utils.region_probabilities(learned_probs),
    }

    branch_regions = [utils.region_probabilities(p) for p in prob_list]
    gt = utils.labels_to_regions(data['label'])

    threshold = config['solver']['support_threshold']
    windows, maps = {}, {}

    for region in REFINED_REGIONS:
        support = gt[region] | (regions['learned'][region] > threshold)

        for branch in branch_regions:
            support |= branch[region] > threshold

        windows[region] = utils.bounding_box(support, config['solver']['margin_voxels'])

        if windows[region] is not None:
            image = data['images'][config['prior']['region_image'][region]]
            maps[region] = prior.weight_maps(image, data['spacing'], windows[region], config['prior'])

    return {
        'case': case, 'data': data, 'prob_list': prob_list, 'gt': gt,
        'mean_probs': mean_probs, 'learned_probs': learned_probs,
        'regions': regions, 'branch_regions': branch_regions,
        'windows': windows, 'maps': maps,
    }


def refine(prepared, region, source, variant, lam, config):
    '''
    Run the prior and the audit certificate for one region.

    Returns:
        tuple: (final full-volume mask, audit record, audit map),
               with the record and map None when the region is empty
    '''

    f = prepared['regions'][source][region]
    window = prepared['windows'][region]

    if window is None:
        return np.zeros(f.shape, dtype=bool), None, None

    s0 = f[window] > 0.5

    # The whole-fragment test uses the proposed weights but never moves a boundary
    if variant == 'prune':
        W = prior.tv_weights(prepared['maps'][region], lam, 'tv_adaptive')
        proposal = audit.prune_fragments(f[window], W, s0)

    else:

        W = prior.tv_weights(prepared['maps'][region], lam, variant)
        proposal = prior.refine_region(f, W, window, config['solver'])[window]

    # Check the certificate, fall back to the network mask if it fails
    final_window, record = audit.certify(f[window], W, s0, proposal)

    final = np.zeros(f.shape, dtype=bool)
    final[window] = final_window

    return final, record, audit.audit_map(f[window], s0, final_window)


def region_score(mask, gt, spacing, config):
    '''
    Tuning objective for one region: the average of Dice and NSD.
    '''

    dice = float(utils.dice_score(*utils.dice_counts(mask, gt)))
    hits, total = utils.surface_counts(mask, gt, spacing, config['evaluation']['nsd_tolerance_mm'])
    nsd = 1.0 if total == 0 else hits / total

    return dice, nsd


def tune_case(case, params, config):
    '''
    Score every lambda for every prior configuration on one training case.
    Each region is refined on its own, so lambda is tuned per region using
    that region's own Dice and NSD.
    '''

    prepared = prepare_case(case, params, config)
    spacing = prepared['data']['spacing']
    rows = []

    for name, (source, variant) in TV_CONFIGS.items():
        for region in REFINED_REGIONS:

            for lam in config['prior']['lambdas']:

                mask, _, _ = refine(prepared, region, source, variant, lam, config)
                dice, nsd = region_score(mask, prepared['gt'][region], spacing, config)

                # Presence flags let the analysis split detection from segmentation
                rows.append({'fold': params['fold'], 'case': case, 'config': name,
                             'region': region, 'lambda': lam, 'dice': dice, 'nsd': nsd,
                             'gt_present': bool(prepared['gt'][region].any()),
                             'pred_empty': not mask.any()})

    return rows


def choose_lambdas(tuning):
    '''
    For each fold, configuration and region, the lambda with the best mean
    (Dice + NSD) / 2 over that fold's tuning cases.
    '''

    tuning = tuning.assign(score=(tuning['dice'] + tuning['nsd']) / 2)

    means = tuning.groupby(['fold', 'config', 'region', 'lambda'])['score'].mean().reset_index()
    best = means.loc[means.groupby(['fold', 'config', 'region'])['score'].idxmax()]

    chosen = {}

    for row in best.to_dict('records'):

        chosen.setdefault(row['fold'], {}).setdefault(row['config'], {})[row['region']] = float(row['lambda'])

    return chosen


def config_labels(prepared, params, config):
    '''
    The final label map of every configuration for one case, plus the audit
    records and audit maps from the prior configurations.
    '''

    labels, records, audit_maps = {}, [], {}
    regions = prepared['regions']

    labels['single_best'] = np.argmax(prepared['prob_list'][params['best_branch']], axis=0)
    labels['mean_argmax'] = np.argmax(prepared['mean_probs'], axis=0)

    # Each region has its own branch weight; blends are shared when weights repeat
    blends = {}
    for r in REFINED_REGIONS:
        weight = params['labelwise'][r][0]

        if weight not in blends:
            blends[weight] = fusion.labelwise_regions(*prepared['prob_list'][:2], weight)

    labels['labelwise_2023'] = utils.regions_to_labels({
        r: fusion.labelwise_mask(blends[params['labelwise'][r][0]][r], *params['labelwise'][r][1:])
        for r in REFINED_REGIONS
    })

    labels['mean_threshold'] = utils.regions_to_labels({r: regions['mean'][r] > 0.5 for r in REFINED_REGIONS})
    labels['learned'] = utils.regions_to_labels({r: regions['learned'][r] > 0.5 for r in REFINED_REGIONS})

    for name, (source, variant) in TV_CONFIGS.items():
        masks = {}

        for region in REFINED_REGIONS:

            lam = params['lambdas'][name][region]
            masks[region], record, audit_map = refine(prepared, region, source, variant, lam, config)

            if record is not None:

                # Volumes in mL (voxel count * voxel volume in mm^3 / 1000)
                voxel_ml = np.prod(prepared['data']['spacing']) / 1000
                s0_voxels = int(np.count_nonzero(regions[source][region] > 0.5))
                change = record['voxels_added'] - record['voxels_removed']

                records.append({'config': name, 'region': region, 'lambda': lam,
                                's0_volume_ml': s0_voxels * voxel_ml,
                                'volume_change_ml': change * voxel_ml, **record})
                
                audit_maps[(name, region)] = audit_map

        labels[name] = utils.regions_to_labels(masks)

    for name in labels:
        labels[name] = labels[name].astype(np.uint8)

    return labels, records, audit_maps


def stratum_of(sigma, strata):
    '''
    Name of the margin type each boundary voxel falls in, from its sigma*.
    '''

    names = np.full(sigma.shape, '', dtype=object)

    for name, (low, high) in strata.items():

        names[(sigma >= low) & (sigma < high)] = name

    return names


def evaluate_case(case, params, config):
    '''
    Evaluate every configuration on one held-out case.

    Returns:
        tuple: (metric rows, boundary rows, audit rows)
    '''

    prepared = prepare_case(case, params, config)
    spacing = prepared['data']['spacing']

    gt = prepared['gt']

    tolerance = config['evaluation']['nsd_tolerance_mm']
    cap = config['evaluation']['shift_cap_mm']
    labels, records, _ = config_labels(prepared, params, config)

    base = {'case': case, 'fold': params['fold']}
    metric_rows, boundary_rows = [], []

    for name, label in labels.items():
        pred = utils.labels_to_regions(label)

        for region in EVAL_REGIONS:

            tp, fp, fn = utils.dice_counts(pred[region], gt[region])
            hits, total = utils.surface_counts(pred[region], gt[region], spacing, tolerance)
            false_pieces, missed_pieces = utils.component_errors(pred[region], gt[region])

            metric_rows.append({
                **base, 'config': name, 'region': region,
                'tp': tp, 'fp': fp, 'fn': fn, 'nsd_hits': hits, 'nsd_total': total,
                'volume_pred_ml': utils.volume_ml(pred[region], spacing),
                'volume_gt_ml': utils.volume_ml(gt[region], spacing),
                'false_pieces': false_pieces, 'missed_pieces': missed_pieces,
            })

        # Boundary shift, grouped by how sharp the true margin is
        for region in REFINED_REGIONS:
            coords, shift = utils.boundary_shift(pred[region], gt[region], spacing, cap)

            if coords is None:
                continue

            window = prepared['windows'][region]
            local = tuple(c - w.start for c, w in zip(coords, window))

            strata = stratum_of(prepared['maps'][region]['sigma_star'][local],
                                config['evaluation']['strata'])

            for stratum in config['evaluation']['strata']:

                in_stratum = strata == stratum

                if in_stratum.any():
                    boundary_rows.append({
                        **base, 'config': name, 'region': region, 'stratum': stratum,
                        'n_voxels': int(in_stratum.sum()),
                        'mean_shift_mm': float(shift[in_stratum].mean()),
                        'mean_abs_shift_mm': float(np.abs(shift[in_stratum]).mean()),
                    })

    audit_rows = [{**base, **record} for record in records]

    return metric_rows, boundary_rows, audit_rows


def to_json(params):
    '''
    Make the fold parameters JSON friendly for saving.
    '''

    return {
        'fold': params['fold'],
        'omega': np.round(params['omega'], 4).tolist(),
        'beta': np.round(params['beta'], 4).tolist(),
        'best_branch': params['best_branch'],
        'labelwise': {r: list(v) for r, v in params['labelwise'].items()},
        'lambdas': params['lambdas'],
    }


def run_experiments(config, n_jobs=None, max_cases=None):
    '''
    Full nested cross-validation: scan cases, fit each fold, tune lambda on
    training cases, then evaluate every configuration on the held-out fold.
    '''

    exp = config['experiment']
    n_jobs = n_jobs if n_jobs else exp['n_jobs']
    max_cases = max_cases if max_cases else exp['max_cases']

    results_dir = Path(config['output']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)

    print("\nFinding cases")

    cases = utils.discover_cases(config)

    if max_cases:

        cases = cases[:max_cases]
        print(f"  Limited to the first {len(cases)} cases")

    if len(config['data']['branches']) != 2:

        raise ValueError("The experiment expects exactly two branches (the paper ensemble).")

    folds = assign_folds(cases, exp['n_folds'], exp['seed'])
    run_parallel(scan_case, [(case, config) for case in cases], n_jobs, "Scanning cases")

    print("\nFitting fusion and baselines per fold")

    params = {}

    for fold in range(exp['n_folds']):

        train = [c for c in cases if folds[c] != fold]
        params[fold] = fit_fold(fold, train, config)

    rng = np.random.default_rng(exp['seed'])
    tune_jobs = []

    for fold in range(exp['n_folds']):
        train = [c for c in cases if folds[c] != fold]
        picked = rng.choice(train, size=min(exp['tune_cases_per_fold'], len(train)), replace=False)
        tune_jobs += [(case, params[fold], config) for case in picked]

    tuning_rows = []

    for rows in run_parallel(tune_case, tune_jobs, n_jobs, "Tuning lambda"):
        tuning_rows += rows

    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(results_dir / 'tuning.csv', index=False)

    for fold, chosen in choose_lambdas(tuning).items():
        params[fold]['lambdas'] = chosen

    eval_jobs = [(case, params[folds[case]], config) for case in cases]
    outputs = run_parallel(evaluate_case, eval_jobs, n_jobs, "Evaluating held-out cases")

    # One row list per output file, filled case by case
    metric_rows, boundary_rows, audit_rows = [], [], []
    
    for case_metrics, case_boundary, case_audit in outputs:
        metric_rows += case_metrics
        boundary_rows += case_boundary
        audit_rows += case_audit

    pd.DataFrame(metric_rows).to_csv(results_dir / 'metrics.csv', index=False)
    pd.DataFrame(boundary_rows).to_csv(results_dir / 'boundary.csv', index=False)
    pd.DataFrame(audit_rows).to_csv(results_dir / 'audit.csv', index=False)

    with open(results_dir / 'fold_params.json', 'w') as f:
        json.dump({str(k): to_json(v) for k, v in params.items()}, f, indent=2)

    print(f"\nExperiment results saved to {results_dir}")
