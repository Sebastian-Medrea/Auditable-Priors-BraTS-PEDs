"""
Draw the report figures from results/ and sample_cases/.

    fig2_cohort.pdf        three sample cases on FLAIR with their labels
    fig3_presence.pdf      cases without a region that are predicted empty, before and after
    fig4_examples.pdf      gallery of held-out cases (truth, original, fusion, ours)
    fig5_tradeoff.pdf      real cysts kept vs false cysts removed at each lambda
    fig6_prior_rows.pdf    plain, edge and edge + margin TV on one cyst at lambda = 0.8
    fig7_boundary.pdf      extra inward shift of cyst boundaries by margin type
    fig8_certificate.pdf   evidence overruled vs boundary removed for every refinement

Fig. 1 (the method overview) is a diagram drawn in TikZ, so only its PDF is
in figures/. Run python run.py analyze first, since some charts read its tables.

CSC2529 Computational Imaging
Sebastian Medrea
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

import audit
import prior
from results_analysis import NAMES


# One color per method, used in every chart
COLORS = {'learned_tv': '#C27A12', 'learned_tv_edge': '#B04A93', 'learned_tv_adaptive': '#1F6FD1',
           'before': '#9AA6B8'}
LEGEND = {'learned_tv': 'Plain TV', 'learned_tv_edge': 'Edge TV', 'learned_tv_adaptive': 'Edge + margin TV (ours)'}

# Tumor sub-region colors (labels 1 ET, 2 NET, 3 cyst, 4 edema)
REGION_COLORS = {1: '#FFD23F', 2: '#FF5D73', 3: '#62E3F0', 4: '#5BD67A'}
REGION_NAMES = {1: 'ET', 2: 'NET', 3: 'Cyst', 4: 'Edema'}

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.bbox': 'tight', 'savefig.dpi': 300})


def save(fig, figures_dir, name):

    fig.savefig(figures_dir / f"{name}.pdf")
    fig.savefig(figures_dir / f"{name}.png")

    plt.close(fig)
    print(f"saved {name}")


def normalize(image):
    '''
    Stretch an MRI slice to [0, 1] between its 1st and 99.5th percentile.
    '''

    image = image.astype(np.float32)
    low, high = np.percentile(image[image > 0], [1, 99.5])

    return np.clip((image - low) / (high - low + 1e-6), 0, 1)


def overlay(ax, image, label, alpha=0.5):
    '''
    Show a grayscale slice with the tumor labels colored on top.
    '''

    rgb = np.repeat(image[..., None], 3, axis=2)

    for value, color in REGION_COLORS.items():
        inside = label == value
        rgb[inside] = (1 - alpha) * rgb[inside] + alpha * np.array(to_rgb(color))

    ax.imshow(rgb, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])


def region_legend(fig):

    handles = [Patch(color=REGION_COLORS[k], label=REGION_NAMES[k]) for k in REGION_COLORS]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))


def busiest_slice(mask):
    '''
    Axial slice with the most voxels of the mask.
    '''

    return int(np.argmax(mask.sum(axis=(1, 2))))


def cohort_figure(sample_dir, figures_dir):
    '''
    Fig. 2: how much the sub-regions vary between children.
    '''

    cases = ['BraTS-PED-00141-000', 'BraTS-PED-00031-000', 'BraTS-PED-00156-000']
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6))

    for ax, case in zip(axes, cases):

        data = np.load(sample_dir / f"{case}.npz")
        gt = data['gt']

        z = busiest_slice(gt > 0)
        overlay(ax, normalize(data['image_t2f'][z]), gt[z])

        present = [REGION_NAMES[k] for k in REGION_COLORS if (gt == k).any()]
        ax.set_title(', '.join(present), fontsize=10)

    region_legend(fig)
    save(fig, figures_dir, 'fig2_cohort')


def presence_figure(tables_dir, figures_dir):
    '''
    Fig. 3: share of cases without a region that are predicted empty, before
    and with our prior, with fixed and broken cases and the McNemar p-value.
    '''

    detection = pd.read_csv(tables_dir / 'detection.csv')
    fig, ax = plt.subplots(figsize=(6.6, 4.0))

    y, ticks, labels = 0, [], []

    for region, name in [('ET', 'Enhancing tumor'), ('CC', 'Cyst'), ('ED', 'Edema')]:
        ax.text(57, y - 0.6, name, fontweight='bold')

        for _, row in detection[detection.region == region].iterrows():

            before, after = 100 * row.empty_before, 100 * row.empty_after
            ax.plot([before, after], [y, y], color='#D3DCE8', lw=6, zorder=1)
            ax.scatter([before], [y], s=80, color=COLORS['before'], zorder=2)
            ax.scatter([after], [y], s=80, color=COLORS['learned_tv_adaptive'], zorder=2)
            ax.text(max(before, after) + 2, y, f"{after - before:+.1f}  {row.fixed} fixed, {row.broken} broken, "
                    f"p = {row.p_mcnemar:.2g}", va='center', fontsize=8, color='#55667F')

            ticks.append(y)
            labels.append(row.before.split(') ')[1])
            y += 1

        y += 1

    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(57, 135)
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.set_xlabel('Cases correctly predicted empty (%)')
    ax.scatter([], [], color=COLORS['before'], label='before')
    ax.scatter([], [], color=COLORS['learned_tv_adaptive'], label='with the prior')
    ax.legend(loc='lower center', bbox_to_anchor=(0.4, 1.04), ncol=2, frameon=False)
    save(fig, figures_dir, 'fig3_presence')


def examples_figure(sample_dir, figures_dir):
    '''
    Fig. 4: held-out cases (columns) for the truth and three methods (rows).
    '''

    columns = [('BraTS-PED-00192-000', 'image_t2w', 'false cyst removed'),
               ('BraTS-PED-00169-000', 'image_t2w', 'false cyst removed'),
               ('BraTS-PED-00022-000', 'image_t1c', 'false ET removed'),
               ('BraTS-PED-00141-000', 'image_t2w', 'real cyst kept'),
               ('BraTS-PED-00099-000', 'image_t2w', 'failure: cyst shrunk')]
    
    rows = [('gt', 'Truth'), ('label_mean_argmax', 'Original'), ('label_learned', 'Fusion'),
            ('label_learned_tv_adaptive', 'Ours')]

    fig, axes = plt.subplots(len(rows), len(columns), figsize=(9, 7.4))

    for j, (case, sequence, title) in enumerate(columns):
        data = np.load(sample_dir / f"{case}.npz")

        # Center on the structure the column is about: the false piece or the true cyst
        if title.startswith('false cyst'):
            focus = (data['label_mean_argmax'] == 3) | (data['label_learned'] == 3)

        elif title.startswith('false ET'):
            focus = data['label_learned'] == 1

        else:
            focus = data['gt'] == 3

        z = busiest_slice(focus)

        image = normalize(data[sequence][z])

        for i, (key, name) in enumerate(rows):
            overlay(axes[i, j], image, data[key][z])

            if j == 0:
                axes[i, j].set_ylabel(name, fontweight='bold')

        axes[0, j].set_title(title, fontsize=9)

    region_legend(fig)

    save(fig, figures_dir, 'fig4_examples')


def tradeoff_figure(tables_dir, figures_dir):
    '''
    Fig. 5: one point per lambda, real cysts kept against false cysts removed.
    '''

    matched = pd.read_csv(tables_dir / 'matched_lambda.csv')
    fig, ax = plt.subplots(figsize=(5.0, 4.0))

    for config in ['learned_tv', 'learned_tv_edge', 'learned_tv_adaptive']:
        curve = matched[matched.config == NAMES[config]].sort_values('lambda')
        ax.plot(100 * curve.false_removed, 100 * curve.real_kept, marker='o', color=COLORS[config],
                label=LEGEND[config])

    ax.set_xlabel('False cysts removed (%)')
    ax.set_ylabel('Real cysts kept (%)')
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, loc='lower left')
    save(fig, figures_dir, 'fig5_tradeoff')


def prior_rows_figure(sample_dir, figures_dir, solver_config, lam=0.8):
    '''
    Fig. 6: the three priors on one held-out cyst at the same lambda. Each row
    shows the weight W, the refined mask against the truth, and the audit map.
    '''

    data = np.load(sample_dir / 'BraTS-PED-00141-000.npz')
    g = data['g_CC'].astype(np.float32)
    h = data['h_CC'].astype(np.float32)

    # The weight maps only exist inside the solver window
    inside = np.nonzero(np.isfinite(g))
    window = tuple(slice(i.min(), i.max() + 1) for i in inside)
    f = data['prob_learned_CC'].astype(np.float32)
    s0 = f[window] > 0.5

    truth = data['gt'] == 3
    z = busiest_slice(truth)
    image = normalize(data['image_t2w'][z])[window[1], window[2]]
    zw = z - window[0].start

    priors = [('Plain TV', np.full(g[window].shape, lam, dtype=np.float32)),
              ('Edge TV', lam * g[window]),
              ('Edge + margin TV', lam * g[window] * h[window])]

    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.0))

    for i, (name, W) in enumerate(priors):

        # Same solve and certificate check as the experiment
        refined = prior.refine_region(f, W, window, solver_config)[window]
        final, record = audit.certify(f[window], W, s0, refined)
        changes = audit.audit_map(f[window], s0, final)

        print(f"{name}: overruled {record['evidence_overruled']:.1f}, removed {record['perimeter_removed']:.1f}, "
              f"certified {record['certified']}")

        axes[i, 0].imshow(W[zw] / lam, cmap='viridis', vmin=0, vmax=1)
        axes[i, 1].imshow(image, cmap='gray')
        axes[i, 1].contour(truth[window][zw], levels=[0.5], colors='#D1363F', linewidths=1.2)

        if final[zw].any():
            axes[i, 1].contour(final[zw], levels=[0.5], colors='#1F6FD1', linewidths=1.2, linestyles='--')

        # Audit map: red where voxels were removed, blue where added
        axes[i, 2].imshow(image * 0.55, cmap='gray', vmin=0, vmax=1)
        audit_rgba = np.zeros(changes[zw].shape + (4,))
        audit_rgba[changes[zw] < 0] = to_rgb('#D1363F') + (0.9,)
        audit_rgba[changes[zw] > 0] = to_rgb('#1F6FD1') + (0.9,)
        axes[i, 2].imshow(audit_rgba)

        axes[i, 0].set_ylabel(name, fontweight='bold')

        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])

    for ax, title in zip(axes[0], ['prior weight W / lambda', 'result (truth red)', 'audit map']):
        ax.set_title(title, fontsize=10)

    save(fig, figures_dir, 'fig6_prior_rows')


def boundary_figure(tables_dir, figures_dir):
    '''
    Fig. 7: extra inward shift of true cyst boundaries caused by each prior,
    grouped by margin width, with 95% bootstrap intervals.
    '''

    pulls = pd.read_csv(tables_dir / 'boundary_shift.csv')
    pulls = pulls[pulls.region == 'CC']
    strata = ['sharp', 'intermediate', 'gradual']

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    width = 0.26

    for j, config in enumerate(['learned_tv', 'learned_tv_edge', 'learned_tv_adaptive']):

        rows = pulls[pulls.config == NAMES[config]].set_index('stratum').loc[strata]
        x = np.arange(3) + (j - 1) * width

        ax.bar(x, rows.pull_mm, width * 0.9, color=COLORS[config], label=LEGEND[config].replace(' (ours)', ''),
               yerr=[rows.pull_mm - rows.ci_low, rows.ci_high - rows.pull_mm], capsize=3)

    ax.set_xticks(range(3))
    ax.set_xticklabels(['Sharp\n< 1.5 mm', 'Intermediate\n1.5-3 mm', 'Gradual\n>= 3 mm'])
    ax.set_xlabel('True margin width sigma*')
    ax.set_ylabel('Extra inward shift (mm)')
    ax.legend(frameon=False, ncol=3, loc='upper center', fontsize=8)
    save(fig, figures_dir, 'fig7_boundary')


def certificate_figure(results_dir, figures_dir):
    '''
    Fig. 8: every refinement that changed the mask. Below the dashed line the
    certificate holds, above it the network mask is kept.
    '''

    records = pd.read_csv(results_dir / 'audit.csv')
    changed = records[records.evidence_overruled > 0]
    ok = changed[changed.certified]
    failed = changed[~changed.certified]

    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    limits = [1e-2, 3e4]
    ax.fill_between(limits, limits, [limits[1]] * 2, color='#D1363F', alpha=0.1, lw=0)
    ax.plot(limits, limits, 'k--', lw=1)
    ax.scatter(ok.perimeter_removed.clip(lower=1e-2), ok.evidence_overruled, s=4, alpha=0.4,
               color=COLORS['learned_tv_adaptive'], label=f"certified ({len(ok):,})")
    ax.scatter(failed.perimeter_removed, failed.evidence_overruled, s=40, color='#D1363F',
               label=f"fell back ({len(failed)})")

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_xlabel('Weighted boundary removed')
    ax.set_ylabel('Evidence overruled')
    ax.legend(frameon=False, loc='upper left')

    save(fig, figures_dir, 'fig8_certificate')


def make_figures(config):
    '''
    Draw every report figure that comes from data.
    '''

    results_dir = Path(config['output']['results_dir'])
    tables_dir = results_dir / 'tables'
    sample_dir = Path(config['output']['sample_dir'])
    figures_dir = Path(config['output']['figures_dir'])
    figures_dir.mkdir(parents=True, exist_ok=True)

    if not (tables_dir / 'detection.csv').exists():
        
        print("Run python run.py analyze first, the charts read its tables.")
        return

    print("\nCHARTS")

    presence_figure(tables_dir, figures_dir)
    tradeoff_figure(tables_dir, figures_dir)
    boundary_figure(tables_dir, figures_dir)
    certificate_figure(results_dir, figures_dir)

    if not any(sample_dir.glob('*.npz')):

        print("No sample cases found, skipping the image figures (see README, Sample cases)")

        return

    print("\nIMAGE FIGURES")
    cohort_figure(sample_dir, figures_dir)
    examples_figure(sample_dir, figures_dir)
    prior_rows_figure(sample_dir, figures_dir, config['solver'])
