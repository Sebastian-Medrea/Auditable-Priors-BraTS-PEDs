"""
Main entry point for the auditable prior segmentation pipeline.

CSC2529 Computational Imaging
Sebastian Medrea

Post-hoc refinement of pediatric brain tumor segmentations: learned fusion of
network probabilities, an anatomy-guided weighted TV prior solved with ADMM,
and an audit certificate that bounds how far the prior can overrule the networks.

Usage:
    python run.py demo                          Run the three priors on the sample cases
    python run.py analyze                       Report tables and numbers from results/
    python run.py figures                       Report figures from results/ and sample_cases/
    python run.py experiments                   Full nested cross-validation (needs the dataset)
    python run.py all                           Experiments, analysis and figures in order

    python run.py experiments --config my.yaml  Use a custom config file
    python run.py experiments --max_cases 10    Quick test on 10 cases
    python run.py experiments --n_jobs 16       Override the number of worker processes
"""

import argparse
import sys

from utils import load_config


def run_demo(config, args):
    '''
    Refine the sample cases with plain, edge and edge + margin TV and print the certificate.
    '''

    from demo import run_demo as demo

    demo(config, lam=args.lam)


def run_analyze(config, args):
    '''
    Build the report tables from the experiment CSVs.
    '''

    from results_analysis import run_analysis

    run_analysis(config)


def run_figures(config, args):
    '''
    Draw the report figures.
    '''

    from figures import make_figures

    make_figures(config)


def run_experiments_step(config, args):
    '''
    Run the cross-validated comparison of every configuration.
    '''

    from experiments import run_experiments

    run_experiments(config, n_jobs=args.n_jobs, max_cases=args.max_cases)


def main():
    '''
    Parse CLI arguments for the selected step.
    Everything reads config.yaml by default; CLI flags override specific settings.
    '''

    parser = argparse.ArgumentParser(
        description="Anatomy-guided, auditable priors for pediatric brain tumor segmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py demo                          Sample cases, a few minutes on a laptop
  python run.py analyze                       Tables in results/tables/
  python run.py figures                       Figures in figures/
  python run.py experiments --n_jobs 16       Full run on a 16-core node
        """
    )

    # Positional arg selects which step to run
    parser.add_argument(
        'pipeline',
        choices=['demo', 'analyze', 'figures', 'experiments', 'all'],
        help="Which step to run"
    )

    # Optional overrides (fall back to config.yaml values if not provided)
    parser.add_argument('--config', default='config.yaml', help="Path to config YAML")
    parser.add_argument('--n_jobs', type=int, help="Number of parallel worker processes")
    parser.add_argument('--max_cases', type=int, help="Only use the first N cases (quick test)")
    parser.add_argument('--lam', type=float, help="One prior strength for every region in the demo")

    args = parser.parse_args()

    # Load config first
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"Config: {args.config}")
    print(f"Step: {args.pipeline}")

    if args.pipeline == 'demo':
        run_demo(config, args)

    elif args.pipeline == 'analyze':
        run_analyze(config, args)

    elif args.pipeline == 'figures':
        run_figures(config, args)

    elif args.pipeline == 'experiments':
        run_experiments_step(config, args)

    elif args.pipeline == 'all':
        print("\nRunning experiments, analysis and figures")
        run_experiments_step(config, args)
        run_analyze(config, args)
        run_figures(config, args)

    print("\nDone.")


if __name__ == '__main__':
    main()
