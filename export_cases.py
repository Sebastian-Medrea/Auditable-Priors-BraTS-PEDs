"""
Export the sample cases used for the qualitative figures and Table 2.

The experiment only saves CSV tables, so this script rebuilds a few held-out
cases with their saved fold parameters (nothing is refitted) and saves a crop
around the tumor with:

    - the four MRI sequences and the ground truth
    - the final label maps of the original ensemble, learned fusion and our prior
    - the learned-fusion region maps f the prior sees
    - for each refined region: g, h, sigma* and edge presence

These are the files in sample_cases/, which figures.py, demo.py and the
Table 2 analysis read.

Usage:
    python export_cases.py
    python export_cases.py --cases BraTS-PED-00141-000 BraTS-PED-00099-000

CSC2529 Computational Imaging
Sebastian Medrea
"""

import argparse
import json
from pathlib import Path
import numpy as np

import experiments
import utils
from utils import REFINED_REGIONS


# The 22 cases in sample_cases/: false pieces removed, real cysts kept or lost,
# the certificate fallback (00071), the failure case (00099) and typical cases
SAMPLE_CASES = [
    'BraTS-PED-00006-000', 'BraTS-PED-00020-000', 'BraTS-PED-00022-000', 'BraTS-PED-00030-000',
    'BraTS-PED-00031-000', 'BraTS-PED-00033-000', 'BraTS-PED-00037-000', 'BraTS-PED-00071-000',
    'BraTS-PED-00083-000', 'BraTS-PED-00094-000', 'BraTS-PED-00097-000', 'BraTS-PED-00099-000',
    'BraTS-PED-00112-000', 'BraTS-PED-00136-000', 'BraTS-PED-00141-000', 'BraTS-PED-00142-000',
    'BraTS-PED-00156-000', 'BraTS-PED-00169-000', 'BraTS-PED-00188-000', 'BraTS-PED-00192-000',
    'BraTS-PED-00227-000', 'BraTS-PED-00266-000',
]

# Label maps the gallery figure shows
SAVED_LABELS = ['mean_argmax', 'learned', 'learned_tv_adaptive']


def load_params(results_dir):
    '''
    Read fold_params.json back into the form experiments.config_labels expects.

    Returns:
        dict: {fold: params}
    '''

    with open(results_dir / 'fold_params.json') as f:
        saved = json.load(f)

    params = {}

    for key, p in saved.items():
        params[int(key)] = {
            'fold': p['fold'],
            'omega': np.array(p['omega']),
            'beta': np.array(p['beta']),
            'best_branch': p['best_branch'],
            'labelwise': {r: tuple(v) for r, v in p['labelwise'].items()},
            'lambdas': p['lambdas'],
        }

    return params


def export_case(case, fold, params, config, out_dir, margin=8):
    '''
    Rebuild one case with its fold's parameters and save the cropped arrays.
    '''

    prepared = experiments.prepare_case(case, params, config)
    labels, _, _ = experiments.config_labels(prepared, params, config)

    # Crop around everything the truth or any saved configuration calls tumor
    support = prepared['gt']['WT'].copy()

    for name in SAVED_LABELS:
        support |= labels[name] > 0

    box = utils.bounding_box(support, margin)

    out = {'fold': fold, 'spacing': np.array(prepared['data']['spacing']),
           'gt': prepared['data']['label'][box]}

    for name, image in prepared['data']['images'].items():
        out[f"image_{name}"] = image[box].astype(np.float16)

    for name in SAVED_LABELS:
        out[f"label_{name}"] = labels[name][box]

    for region in REFINED_REGIONS:
        out[f"prob_learned_{region}"] = prepared['regions']['learned'][region][box].astype(np.float16)

        window = prepared['windows'][region]
        if window is None:
            continue

        # Weight maps only exist inside the solver window, NaN everywhere else
        for key in ('g', 'h', 'sigma_star', 'presence'):

            full = np.full(support.shape, np.nan, dtype=np.float32)
            full[window] = prepared['maps'][region][key]
            
            out[f"{key}_{region}"] = full[box].astype(np.float16)

    np.savez_compressed(out_dir / f"{case}.npz", **out)

    return case


def main():
    '''
    Rebuild and save every requested case.
    '''

    parser = argparse.ArgumentParser(description="Export the sample cases for the figures")
    parser.add_argument('--config', default='config.yaml', help="Path to config YAML")
    parser.add_argument('--cases', nargs='+', default=SAMPLE_CASES, help="Cases to export")
    parser.add_argument('--n_jobs', type=int, default=4, help="Parallel worker processes")
    args = parser.parse_args()

    config = utils.load_config(args.config)
    results_dir = Path(config['output']['results_dir'])
    out_dir = Path(config['output']['sample_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Each case is rebuilt with the parameters of the fold it was held out in
    folds = utils.case_folds(results_dir / 'metrics.csv')
    params = load_params(results_dir)

    jobs = [(case, folds[case], params[folds[case]], config, out_dir) for case in args.cases]
    experiments.run_parallel(export_case, jobs, args.n_jobs, "Exporting cases")

    print(f"\nSaved {len(jobs)} cases to {out_dir}")


if __name__ == '__main__':
    main()
