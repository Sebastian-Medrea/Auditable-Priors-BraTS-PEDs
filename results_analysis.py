"""
Turn the experiment CSVs into table/number structure for report.

Reads results/ (metrics.csv, audit.csv, boundary.csv, tuning.csv) and, for
Table 2, the sample cases. Each section prints its key numbers and saves a
CSV in results/tables/.

    table1_dice_nsd.csv      Table 1, mean per-case Dice and NSD
    paired_tests.csv         Wilcoxon signed-rank + Holm, e.g. ED against label-wise
    detection.csv            Fig. 3, absent cases predicted empty (McNemar) and missed cases
    matched_lambda.csv       Fig. 5, real cysts kept vs false cysts removed at each lambda
    boundary_shift.csv       Fig. 7, inward pull of each prior by margin type
    hypotheses.csv           Edge (H1) and margin (H2) hypothesis tests
    table2_margin_weight.csv Table 2, g and h at true boundary voxels
    certificate.csv          Certificate and volume change summary

Statistics: the patient is the unit, intervals are 95% bootstrap intervals
over patients (5,000 resamples), paired detection uses the exact McNemar test.

CSC2529 Computational Imaging
Sebastian Medrea
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage, stats

from utils import EVAL_REGIONS, REFINED_REGIONS


# Readable names for the configurations, in Table 1 order
NAMES = {
    'single_best': '(i) Best single network',
    'mean_argmax': '(ii) Original ensemble',
    'mean_threshold': '(iii) Mean + 0.5 threshold',
    'labelwise_2023': '(iv) Label-wise thresholds',
    'learned': '(v) Learned fusion',
    'learned_tv': '(vi) + Plain TV',
    'learned_tv_edge': '(vii) + Edge TV',
    'learned_tv_adaptive': '(viii) + Edge + margin TV (ours)',
    'learned_prune': '(ix) + Whole-fragment test',
    'mean_tv_adaptive': '(x) Original ensemble + ours',
}
PRIORS = ['learned_tv', 'learned_tv_edge', 'learned_tv_adaptive']
OURS = 'learned_tv_adaptive'
N_BOOT = 5000
SEED = 2529


def add_scores(metrics):
    '''
    Per-case Dice and NSD from the saved counts. An empty prediction of an
    absent region scores 1, any prediction of an absent region scores 0.
    '''

    denominator = 2 * metrics.tp + metrics.fp + metrics.fn
    metrics['dice'] = np.where(denominator == 0, 1.0, 2 * metrics.tp / denominator.replace(0, 1))

    no_boundary = metrics.nsd_total == 0
    metrics['nsd'] = np.where(no_boundary, (metrics.fp == 0).astype(float),
                              metrics.nsd_hits / metrics.nsd_total.replace(0, 1))

    metrics['gt_present'] = (metrics.tp + metrics.fn) > 0
    metrics['pred_empty'] = (metrics.tp + metrics.fp) == 0

    return metrics


def per_case(metrics, column, region):
    '''
    One column of metrics.csv as a (cases x configurations) table for one region.
    '''

    rows = metrics[metrics.region == region]
    return rows.pivot(index='case', columns='config', values=column)


def bootstrap_ci(values):
    '''
    95% bootstrap interval of the mean, resampling patients.
    '''

    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)

    means = np.zeros(N_BOOT)
    for i in range(N_BOOT):
        sample = rng.integers(0, len(values), len(values))
        means[i] = values[sample].mean()

    return np.percentile(means, [2.5, 97.5])


def wilcoxon_p(differences):
    '''
    Two-sided Wilcoxon signed-rank p-value, ignoring cases with no change.
    '''

    nonzero = differences[np.abs(differences) > 1e-9]
    if len(nonzero) < 6:
        return np.nan

    return stats.wilcoxon(nonzero).pvalue


def mcnemar_p(fixed, broken):
    '''
    Exact McNemar test: only the cases where the two methods disagree count,
    and under no effect a fix is as likely as a break.
    '''

    if fixed + broken == 0:
        return 1.0

    return stats.binomtest(min(fixed, broken), fixed + broken, 0.5).pvalue


def holm(p_values):
    '''
    Holm correction across a family of tests (here, the six regions).
    '''

    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.zeros_like(p_values)
    running_max = 0.0

    for rank, i in enumerate(order):
        running_max = max(running_max, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(running_max, 1.0)

    return adjusted


def cohort(metrics):
    '''
    How often each sub-region is absent from the ground truth.
    '''

    print("\nCOHORT")
    present = metrics[metrics.config == 'learned']
    print(f"{present.case.nunique()} cases")

    for region in ['ET', 'CC', 'ED']:
        rows = present[present.region == region]
        absent = int((~rows.gt_present).sum())
        print(f"{region} absent in {absent} cases ({absent / len(rows):.1%})")


def table1(metrics, tables_dir):
    '''
    Table 1: mean per-case Dice and NSD of every configuration.
    '''

    rows = []
    for config, name in NAMES.items():
        row = {'method': name}
        for metric in ['dice', 'nsd']:
            for region in EVAL_REGIONS:
                values = metrics[(metrics.config == config) & (metrics.region == region)][metric]
                row[f"{metric}_{region}"] = round(values.mean(), 3)
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / 'table1_dice_nsd.csv', index=False)

    print("\nTABLE 1 (MEAN DICE PER CASE)")
    print(table[['method'] + [f"dice_{r}" for r in EVAL_REGIONS]].to_string(index=False))


def paired_tests(metrics, tables_dir):
    '''
    Paired per-case Dice differences with Wilcoxon p-values, Holm-corrected over the regions.
    '''

    comparisons = [(OURS, 'labelwise_2023'), (OURS, 'learned'), ('mean_tv_adaptive', 'mean_argmax')]
    rows = []

    for a, b in comparisons:
        block = []
        for region in EVAL_REGIONS:
            dice = per_case(metrics, 'dice', region)
            difference = (dice[a] - dice[b]).values
            block.append({'a': NAMES[a], 'b': NAMES[b], 'region': region,
                          'mean_difference': difference.mean(), 'p': wilcoxon_p(difference)})

        adjusted = holm([row['p'] for row in block])
        for row, p_holm in zip(block, adjusted):
            row['p_holm'] = p_holm
            rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / 'paired_tests.csv', index=False)

    ed = table[(table.region == 'ED') & (table.b == NAMES['labelwise_2023'])].iloc[0]
    print("\nED DICE, OURS VS LABEL-WISE THRESHOLDS")
    print(f"{ed.mean_difference:+.3f} (Holm p = {ed.p_holm:.1e})")


def detection(metrics, audit, tables_dir):
    '''
    Fig. 3 and Sec. 6.2: cases without a region that are correctly predicted
    empty, the cases with a region that are missed, and the size of what was deleted.
    '''

    pairs = [('mean_argmax', 'mean_tv_adaptive'), ('learned', OURS)]
    rows = []
    print("\nDETECTION (ABSENT REGIONS PREDICTED EMPTY)")

    for region in ['ET', 'CC', 'ED']:
        present = per_case(metrics, 'gt_present', region)['learned']
        empty = per_case(metrics, 'pred_empty', region)

        for before, after in pairs:
            # Absent cases: was the false call cleared (fixed) or a new one made (broken)?
            absent = ~present
            before_ok = empty[before][absent]
            after_ok = empty[after][absent]
            fixed = int((after_ok & ~before_ok).sum())
            broken = int((~after_ok & before_ok).sum())

            # Present cases: how often the region is missed completely
            missed_before = empty[before][present]
            missed_after = empty[after][present]
            newly_missed = int((missed_after & ~missed_before).sum())

            rows.append({'region': region, 'before': NAMES[before], 'after': NAMES[after],
                         'n_absent': int(absent.sum()),
                         'empty_before': before_ok.mean(), 'empty_after': after_ok.mean(),
                         'fixed': fixed, 'broken': broken, 'p_mcnemar': mcnemar_p(fixed, broken),
                         'n_present': int(present.sum()),
                         'missed_before': missed_before.mean(), 'missed_after': missed_after.mean(),
                         'newly_missed': newly_missed})

            print(f"{region:3s} {NAMES[before]:24s} {before_ok.mean():6.1%} -> {after_ok.mean():6.1%}  "
                  f"({fixed} fixed, {broken} broken, p = {mcnemar_p(fixed, broken):.2g}), "
                  f"missed {missed_before.mean():.1%} -> {missed_after.mean():.1%}")

    pd.DataFrame(rows).to_csv(tables_dir / 'detection.csv', index=False)

    # The real cysts newly missed on the original ensemble: how big were they?
    present = per_case(metrics, 'gt_present', 'CC')['mean_argmax']
    empty = per_case(metrics, 'pred_empty', 'CC')
    lost = present & empty['mean_tv_adaptive'] & ~empty['mean_argmax']
    predicted = per_case(metrics, 'volume_pred_ml', 'CC')['mean_argmax'][lost]
    truth = per_case(metrics, 'volume_gt_ml', 'CC')['mean_argmax'][lost]
    print(f"{int(lost.sum())} real cysts newly missed: networks predicted a median of "
          f"{predicted.median():.3f} mL against a true median of {truth.median():.3f} mL")

    # Whole ET and CC regions deleted by our prior
    ours = audit[(audit.config == OURS) & audit.region.isin(['ET', 'CC'])]
    deleted = ours[(ours.s0_volume_ml > 0) & (ours.volume_change_ml <= -ours.s0_volume_ml + 1e-9)]
    print(f"{len(deleted)} whole ET/CC regions deleted, median {deleted.s0_volume_ml.median():.3f} mL")

    # False edema from label-wise thresholds
    ed_present = per_case(metrics, 'gt_present', 'ED')['learned']
    ed_empty = per_case(metrics, 'pred_empty', 'ED')['labelwise_2023']
    print(f"label-wise thresholds: false edema in {int((~ed_empty[~ed_present]).sum())} "
          f"of {int((~ed_present).sum())} edema-free cases")


def matched_lambda(tuning, tables_dir):
    '''
    Fig. 5: at each lambda on the inner tuning cases, the share of real cysts
    kept and the share of false cysts removed, for each prior.
    '''

    cyst = tuning[tuning.region == 'CC']
    rows = []

    for config in PRIORS:
        for lam in sorted(cyst['lambda'].unique()):
            sub = cyst[(cyst.config == config) & (cyst['lambda'] == lam)]
            present = sub[sub.gt_present]
            absent = sub[~sub.gt_present]
            rows.append({'config': NAMES[config], 'lambda': lam,
                         'real_kept': 1 - present.pred_empty.mean(),
                         'false_removed': absent.pred_empty.mean(),
                         'n_present': len(present), 'n_absent': len(absent)})

    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / 'matched_lambda.csv', index=False)

    print("\nMATCHED LAMBDA (CYSTS, TUNING CASES)")
    for lam in [0.4, 0.8]:
        at = table[table['lambda'] == lam].set_index('config')
        plain, edge = at.loc[NAMES['learned_tv']], at.loc[NAMES['learned_tv_edge']]
        print(f"lambda {lam}: real kept {edge.real_kept:.0%} (edge) vs {plain.real_kept:.0%} (plain), "
              f"false removed {edge.false_removed:.0%} vs {plain.false_removed:.0%}")

    # Plain TV at about the same false-cyst removal as edge TV at lambda 0.4
    edge = table[(table.config == NAMES['learned_tv_edge']) & (table['lambda'] == 0.4)].iloc[0]
    plain = table[table.config == NAMES['learned_tv']]
    closest = plain.iloc[(plain.false_removed - edge.false_removed).abs().argmin()]
    print(f"similar removal: edge (lambda 0.4) removes {edge.false_removed:.0%} and keeps {edge.real_kept:.0%}, "
          f"plain (lambda {closest['lambda']}) removes {closest.false_removed:.0%} and keeps {closest.real_kept:.0%}")


def boundary_tests(boundary, tables_dir):
    '''
    Fig. 7 and the two hypotheses. A case counts only when neither method
    missed the region (a missed region has its shift capped at 20 mm).

        pull:  extra inward shift of each prior compared with learned fusion
        H1:    edge TV minus plain TV, absolute boundary error (negative = better)
        H2:    edge + margin TV minus edge TV, signed shift (negative = less pull)
    '''

    boundary = boundary.assign(capped=boundary.mean_abs_shift_mm >= 19.999)
    key = ['case', 'region', 'stratum']
    shift = boundary.pivot_table(index=key, columns='config', values='mean_shift_mm')
    error = boundary.pivot_table(index=key, columns='config', values='mean_abs_shift_mm')
    capped = boundary.pivot_table(index=key, columns='config', values='capped')

    pull_rows, test_rows = [], []

    for region in REFINED_REGIONS:
        for stratum in ['sharp', 'intermediate', 'gradual']:
            rows = (shift.index.get_level_values('region') == region) & \
                   (shift.index.get_level_values('stratum') == stratum)
            s, e, c = shift[rows], error[rows], capped[rows]

            for config in PRIORS:
                ok = (c['learned'] == 0) & (c[config] == 0)
                pull = (s[config] - s['learned'])[ok].dropna().values
                low, high = bootstrap_ci(pull)
                pull_rows.append({'region': region, 'stratum': stratum, 'config': NAMES[config],
                                  'n': len(pull), 'pull_mm': pull.mean(), 'ci_low': low, 'ci_high': high})

            tests = [('H1 edge vs plain, |error|', 'learned_tv_edge', 'learned_tv', e),
                     ('H2 margin vs edge, shift', OURS, 'learned_tv_edge', s)]
            for name, a, b, table in tests:
                ok = (c[a] == 0) & (c[b] == 0)
                difference = (table[a] - table[b])[ok].dropna().values
                low, high = bootstrap_ci(difference)
                test_rows.append({'test': name, 'region': region, 'stratum': stratum, 'n': len(difference),
                                  'mean_mm': difference.mean(), 'ci_low': low, 'ci_high': high,
                                  'p': wilcoxon_p(difference)})

    pulls = pd.DataFrame(pull_rows)
    tests = pd.DataFrame(test_rows)
    pulls.to_csv(tables_dir / 'boundary_shift.csv', index=False)
    tests.to_csv(tables_dir / 'hypotheses.csv', index=False)

    print("\nPLAIN TV INWARD PULL (MM, SHARP / GRADUAL)")
    plain = pulls[pulls.config == NAMES['learned_tv']].set_index(['region', 'stratum'])
    for region in REFINED_REGIONS:
        print(f"{region:3s} {plain.loc[(region, 'sharp'), 'pull_mm']:.2f} / "
              f"{plain.loc[(region, 'gradual'), 'pull_mm']:.2f}")

    print("\nHYPOTHESES (MEAN DIFFERENCE MM, 95% CI, WILCOXON P)")
    for _, t in tests[tests.region.isin(['CC', 'ET'])].iterrows():
        print(f"{t.test:28s} {t.region:3s} {t.stratum:12s} n={t.n:3d}  {t.mean_mm:+.2f} "
              f"[{t.ci_low:+.2f}, {t.ci_high:+.2f}]  p = {t.p:.2g}")


def margin_weight_table(sample_dir, tables_dir):
    '''
    Table 2: why the margin weight h rarely acted. At the true boundary voxels
    of the sample cases, how much of the boundary is gradual, how often a
    gradual margin has no detectable edge, and the median h and g.
    '''

    rows = []
    for path in sorted(Path(sample_dir).glob('*.npz')):
        case = np.load(path)
        regions = {'WT': [1, 2, 3, 4], 'TC': [1, 2, 3], 'ET': [1], 'CC': [3]}

        for region, labels in regions.items():
            if f"sigma_star_{region}" not in case.files:
                continue

            # True boundary voxels: inside the region, next to the outside
            mask = np.isin(case['gt'], labels)
            surface = mask & ~ndimage.binary_erosion(mask)
            sigma = case[f"sigma_star_{region}"].astype(np.float32)
            on_boundary = surface & np.isfinite(sigma)

            for s, presence, h, g in zip(sigma[on_boundary],
                                         case[f"presence_{region}"][on_boundary],
                                         case[f"h_{region}"][on_boundary],
                                         case[f"g_{region}"][on_boundary]):
                rows.append((region, float(s), float(presence), float(h), float(g)))

    if not rows:
        print("\nTABLE 2 skipped, no sample cases found (see README)")
        return

    voxels = pd.DataFrame(rows, columns=['region', 'sigma', 'presence', 'h', 'g'])
    table = []
    for region in REFINED_REGIONS:
        v = voxels[voxels.region == region]
        gradual = v[v.sigma >= 3.0]
        sharp = v[v.sigma < 1.5]
        table.append({'region': region,
                      'gradual_share': len(gradual) / len(v),
                      'no_edge': (gradual.presence < 0.5).mean(),
                      'median_h_gradual': gradual.h.median(),
                      'median_g_sharp': sharp.g.median()})

    table = pd.DataFrame(table)
    table.to_csv(tables_dir / 'table2_margin_weight.csv', index=False)

    print(f"\nTABLE 2 (MARGIN WEIGHT AT TRUE BOUNDARY VOXELS, {len(list(Path(sample_dir).glob('*.npz')))} CASES)")
    print(table.round(3).to_string(index=False))


def certificate(audit, tables_dir):
    '''
    Sec. 6.5: how often the certificate held, the one fallback, and how much
    our prior changed the whole tumor and core volumes.
    '''

    ours = audit[audit.config == OURS].copy()
    ours['change_pct'] = 100 * ours.volume_change_ml.abs() / ours.s0_volume_ml.replace(0, np.nan)

    summary = {
        'refinements': len(audit),
        'certified': int(audit.certified.sum()),
        'changed_mask': int((audit.evidence_overruled > 0).sum()),
        'fallbacks': int(audit.fallback.sum()),
        'median_wt_change_pct': ours[ours.region == 'WT'].change_pct.median(),
        'median_tc_change_pct': ours[ours.region == 'TC'].change_pct.median(),
    }
    pd.DataFrame([summary]).to_csv(tables_dir / 'certificate.csv', index=False)

    print("\nCERTIFICATE")
    print(f"held in {summary['certified']} of {summary['refinements']} refinements "
          f"({summary['changed_mask']} changed the mask)")

    for _, row in audit[audit.fallback].iterrows():
        print(f"fallback: {row.case} {row.region} ({row.config}), {row.s0_volume_ml:.2f} mL, "
              f"evidence overruled {row.evidence_overruled:.3f} > boundary removed {row.perimeter_removed:.3f}")

    print(f"median volume change with our prior: WT {summary['median_wt_change_pct']:.2f}%, "
          f"TC {summary['median_tc_change_pct']:.2f}%")


def run_analysis(config):
    '''
    Build every table from the experiment CSVs and print the report numbers.
    '''

    results_dir = Path(config['output']['results_dir'])
    tables_dir = results_dir / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)

    metrics = add_scores(pd.read_csv(results_dir / 'metrics.csv'))
    audit = pd.read_csv(results_dir / 'audit.csv')
    boundary = pd.read_csv(results_dir / 'boundary.csv')
    tuning = pd.read_csv(results_dir / 'tuning.csv')

    cohort(metrics)
    table1(metrics, tables_dir)
    paired_tests(metrics, tables_dir)
    detection(metrics, audit, tables_dir)
    matched_lambda(tuning, tables_dir)
    boundary_tests(boundary, tables_dir)
    margin_weight_table(config['output']['sample_dir'], tables_dir)
    certificate(audit, tables_dir)

    print(f"\nTables saved to {tables_dir}")
