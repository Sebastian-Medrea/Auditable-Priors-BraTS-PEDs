"""
Run the method end to end on the sample cases, no dataset or GPU needed.

For every sample case this reads the learned-fusion region maps f and the MRI,
builds the weight W from the MRI (edge term g and margin term h), refines each
region with plain, edge and edge + margin TV, checks the certificate, and
compares the result with the ground truth. Each prior uses the lambda chosen
for that case's fold in the experiment, or one shared lambda with --lam.

Output:
    - A printed summary per case (ET and cyst Dice before and after, certificate)
    - results/demo_results.csv with every case, prior and region

The sample crops are tight around the tumor, so g and h near the crop edge
differ a little from the full run. Use results/ for the report numbers.

CSC2529 Computational Imaging
Sebastian Medrea
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

import audit
import prior
import utils
from utils import REFINED_REGIONS


# Demo name: (experiment configuration, TV variant)
VARIANTS = {'plain': ('learned_tv', 'tv'), 'edge': ('learned_tv_edge', 'tv_edge'),
            'ours': ('learned_tv_adaptive', 'tv_adaptive')}


def refine_case(data, config, lambdas):
    '''
    Refine all four regions of one case with each prior.
    lambdas[config_name][region] is the prior strength to use.

    Returns:
        tuple: ({variant: label map}, list of certificate records)
    '''

    spacing = tuple(data['spacing'])
    labels, records = {}, []

    # The network's own masks, rebuilt into a label map the same way
    network = {r: data[f"prob_learned_{r}"].astype(np.float32) > 0.5 for r in REFINED_REGIONS}
    labels['network'] = utils.regions_to_labels(network)

    for name, (config_name, variant) in VARIANTS.items():
        masks = {}

        for region in REFINED_REGIONS:
            f = data[f"prob_learned_{region}"].astype(np.float32)

            # Crop around anything the networks think might be this region
            window = utils.bounding_box(f > config['solver']['support_threshold'],
                                        config['solver']['margin_voxels'])
            if window is None:

                masks[region] = np.zeros(f.shape, dtype=bool)
                continue

            # W from the MRI sequence that shows this region's boundary best
            image = data[f"image_{config['prior']['region_image'][region]}"].astype(np.float32)
            maps = prior.weight_maps(image, spacing, window, config['prior'])

            W = prior.tv_weights(maps, lambdas[config_name][region], variant)

            # Solve, threshold at 1/2, then check the certificate
            refined = prior.refine_region(f, W, window, config['solver'])
            s0 = f[window] > 0.5

            final, record = audit.certify(f[window], W, s0, refined[window])

            masks[region] = np.zeros(f.shape, dtype=bool)
            masks[region][window] = final

            records.append({'prior': name, 'region': region, **record})

        labels[name] = utils.regions_to_labels(masks)

    return labels, records


def run_demo(config, lam=None):
    '''
    Refine every sample case and print how the three priors compare.
    '''

    sample_dir = Path(config['output']['sample_dir'])
    paths = sorted(sample_dir.glob('*.npz'))

    if not paths:

        print(f"No sample cases in {sample_dir}. See the README for the download link.")
        return

    # Lambda chosen in each fold by the nested cross-validation
    with open(Path(config['output']['results_dir']) / 'fold_params.json') as f:
        fold_lambdas = {int(k): v['lambdas'] for k, v in json.load(f).items()}

    setting = f"LAMBDA = {lam}" if lam else "LAMBDA TUNED PER FOLD"

    print(f"\nDEMO ({len(paths)} SAMPLE CASES, {setting})")
    print(f"{'case':22s} {'ET Dice (network / plain / edge / ours)':42s} {'cyst Dice (network / plain / edge / ours)'}")

    rows = []

    for path in paths:
        data = np.load(path)
        case = path.stem
        gt = utils.labels_to_regions(data['gt'])

        if lam:
            lambdas = {}

            for config_name, _ in VARIANTS.values():
                lambdas[config_name] = {region: lam for region in REFINED_REGIONS}
        else:

            lambdas = fold_lambdas[int(data['fold'])]

        labels, records = refine_case(data, config, lambdas)

        # Dice of every method for every evaluated region
        dice = {}

        for method, label in labels.items():
            pred = utils.labels_to_regions(label)

            for region in ['WT', 'TC', 'ET', 'CC']:

                dice[(method, region)] = float(utils.dice_score(*utils.dice_counts(pred[region], gt[region])))
                rows.append({'case': case, 'method': method, 'region': region, 'dice': dice[(method, region)]})

        for record in records:

            rows.append({'case': case, 'method': record['prior'], 'region': record['region'],
                         'certified': record['certified'], 'evidence_overruled': record['evidence_overruled'],
                         'boundary_removed': record['perimeter_removed']})

        methods = ['network', 'plain', 'edge', 'ours']

        et = ' / '.join(f"{dice[(m, 'ET')]:.2f}" for m in methods)
        cc = ' / '.join(f"{dice[(m, 'CC')]:.2f}" for m in methods)

        print(f"{case:22s} {et:42s} {cc}")

    table = pd.DataFrame(rows)
    out_path = Path(config['output']['results_dir']) / 'demo_results.csv'
    table.to_csv(out_path, index=False)

    # Summary over all sample cases
    certified = table.dropna(subset=['certified'])

    print("\nCERTIFICATE")
    print(f"held in {int(certified.certified.sum())} of {len(certified)} refinements")

    mean_dice = table.dropna(subset=['dice']).groupby(['method', 'region']).dice.mean().unstack()

    print("\nMEAN DICE")

    mean_dice = mean_dice.loc[['network', 'plain', 'edge', 'ours'], ['WT', 'TC', 'ET', 'CC']]
    mean_dice.index.name = None
    mean_dice.columns.name = None
    
    print(mean_dice.round(3).to_string())
    print(f"\nSaved {out_path}")
