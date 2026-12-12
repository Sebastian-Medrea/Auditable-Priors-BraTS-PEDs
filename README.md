# Anatomy-Guided, Auditable Priors for Pediatric Brain Tumor Segmentation

CSC2529 Computational Imaging, Course Project (University of Toronto, Fall 2026)

Sebastian Medrea, IMICS Lab, The Hospital for Sick Children

## About

Our lab's BraTS-PEDs 2026 ensemble ([MICCAI code](https://github.com/IMICSLab/MICCAI-BraTS-PEDs-2026)) segments the whole tumor well but often predicts small false fragments of enhancing tumor (ET) and cysts (CC), which are absent in many children. This project refines the ensemble's output after training, using the computational imaging recipe of a data term plus a prior solved with an optimizer:

1. **Learned fusion.** The two networks are combined in log space with a trust weight per network and label, p(k|x) ∝ exp(β_k + Σ_b ω_{b,k} log p_b(k|x)), and the nested regions (WT, TC, ET, CC) are decoded as conditional probabilities.

2. **MRI-guided weighted TV.** Each region map f is denoised with weighted total variation, min_u ½‖u − f‖² + Σ W|Du|, solved with ADMM. The boundary price W = λ·g·h is read from the MRI: g is low on strong edges such as a cyst wall on T2, and h is low on gradual margins measured by scale selection. The refined mask is {u > ½}.

3. **Certificate.** Thresholding the TV solution gives the exact best binary mask, so every refinement is checked against the network's own mask: the network evidence the prior overruled can never exceed the weighted boundary it removed. If the check fails, the network mask is kept.

All fitted settings (fusion weights, λ, and every baseline's settings) are chosen with nested five-fold cross-validation at the patient level.

## Dataset

The networks were trained on the public **BraTS-PEDs** release on The Cancer Imaging Archive ([TCIA BraTS-PEDs collection](https://www.cancerimagingarchive.net/collection/brats-peds/)), which holds the 2023 challenge cohorts: 257 labeled cases from the Children's Brain Tumor Network (116), the International DIPG/DMG Registry (80) and DFCI-BCH-BWH (61). The 294 cases of the 2026 challenge are restricted to the challenge team, so both MICCAI branches were retrained on this public release (800 epochs, five folds) on the SickKids research cluster. The scans are not included in this repo.

Label convention: 0 background, 1 ET, 2 NET, 3 CC, 4 ED.

## What is included

| Folder | Contents |
|--------|----------|
| `results/` | Per-case outputs of the full experiment on all 257 cases (`metrics.csv`, `audit.csv`, `boundary.csv`, `tuning.csv`, `fold_params.json`). Every table and number in the report is rebuilt from these. |
| `sample_cases/` | 22 held-out cases, cropped around the tumor: the four MRI sequences, ground truth, the learned-fusion probability maps, the weight maps g and h, and three final label maps. Used by the demo, the image figures and Table 2. Download `sample_cases.zip` from the [Releases page](https://github.com/Sebastian-Medrea/Auditable-Priors-BraTS-PEDs/releases) and unzip it into the project folder (about 340 MB). |
| `figures/` | Figures drawn by `figures.py`. `figures/report/` has the exact versions used in the report. |

The full probability maps for all 257 cases are about 7 GB, so they are not in the repo. They can be regenerated with the training scripts in `hpc/`.

## Setup

1. **Create the environment**

    ```bash
    conda env create -f environment.yml
    conda activate auditable-priors
    ```

   The post-hoc pipeline runs on CPU and needs no PyTorch or GPU. Without conda, a plain virtual environment works too (Python 3.10 or newer):

    ```bash
    python -m venv .venv
    .venv\Scripts\activate          # Windows (on macOS/Linux: source .venv/bin/activate)
    pip install numpy scipy pandas matplotlib pyyaml SimpleITK
    ```

2. **Get the sample cases** (only needed for `demo` and the image figures)

   Unzip `sample_cases.zip` so the files sit in `sample_cases/BraTS-PED-xxxxx-000.npz`. You do not need to download or use all these sample cases as the methods work on the already trained probability maps.

## Running

Everything runs through `run.py`:

```bash
python run.py analyze      # every report table and number, from results/
python run.py figures      # report figures, from results/ and sample_cases/
python run.py demo         # run the three priors on the sample cases (a few minutes)
python run.py experiments  # full nested cross-validation (needs the dataset, see below)
python run.py all          # experiments, analyze and figures in order
```

### Optional flags

```bash
python run.py demo --lam 0.8                # one prior strength for every region
python run.py experiments --max_cases 10    # quick test on 10 cases
python run.py experiments --n_jobs 16       # number of worker processes
python run.py analyze --config my.yaml      # custom config file
```

### What each step prints and saves

`analyze` prints the numbers in the report and saves one CSV per result in `results/tables/`:

| File | In the report |
|------|---------------|
| `table1_dice_nsd.csv` | Table 1, mean per-case Dice and NSD of all 10 methods |
| `paired_tests.csv` | Wilcoxon signed-rank tests with Holm correction (e.g. ED against label-wise thresholds) |
| `detection.csv` | Fig. 3, absent cases predicted empty (McNemar), missed real regions |
| `matched_lambda.csv` | Fig. 5, real cysts kept vs false cysts removed at each λ |
| `boundary_shift.csv` | Fig. 7, inward pull of each prior by margin width |
| `hypotheses.csv` | Edge and margin hypothesis tests with bootstrap intervals |
| `table2_margin_weight.csv` | Table 2, g and h at true boundary voxels of the sample cases |
| `certificate.csv` | Certificate held in 4,654 of 4,655 refinements, volume change |

`demo` prints the ET and cyst Dice of the network, plain TV, edge TV and our prior for each sample case, checks the certificate for every refinement, and saves `results/demo_results.csv`. The sample crops are tight around the tumor, so g and h near the crop edge differ a little from the full run. Use `results/` for the report numbers.

`figures` saves Figs. 2 to 8 as PDF and PNG in `figures/`. Fig. 1 is a diagram drawn in TikZ, so only its PDF is included.

## Configuration

All settings are in `config.yaml`, matching the values in the report: λ grid, edge smoothing and percentile, scale-selection scales, the sharp and gradual thresholds for h, ADMM tolerance, NSD tolerance and the margin strata. Only the data paths need changing to rerun the experiment.

## Reproducing the networks (optional)

The `hpc/` scripts retrain the two MICCAI branches on the public data with nnU-Net v2 and save the out-of-fold probability maps the pipeline reads. They follow the [MICCAI repo](https://github.com/IMICSLab/MICCAI-BraTS-PEDs-2026) setup, so clone it first and build its training environment (`requirements/nnunetv2_training_freeze.txt`).

```bash
python hpc/prepare_dataset.py --input /path/to/BraTS-PEDs --output $nnUNet_raw   # nnU-Net raw format, with a label check
bash hpc/setup_trainers.sh           # copy the MICCAI trainers into the installed nnU-Net
sbatch hpc/preprocess.sh             # nnU-Net planning and preprocessing
python hpc/use_miccai_splits.py      # same five folds as the MICCAI submission
bash hpc/submit_all.sh               # 2 branches x 5 folds on the cluster (or hpc/train_all_local.sh on one GPU)
```

Folder paths and the epoch count are set once in `hpc/env.sh`. Then point the `data` section of `config.yaml` at the images, labels and the two results folders and run `python run.py experiments`. `python export_cases.py` (or `sbatch hpc/export_cases.sh`) rebuilds the sample cases from a finished run.

## Files

| File | Description |
|------|-------------|
| `run.py` | Main CLI entry point |
| `fusion.py` | Step 1: learned log-linear fusion, plus the mean and label-wise (2023 winner) baselines |
| `prior.py` | Step 2: edge term g, scale selection σ*, margin term h, weighted TV solved with ADMM |
| `audit.py` | Step 3: weighted perimeter, binary energy, certificate check, whole-fragment test, audit map |
| `experiments.py` | Nested cross-validation of all configurations on the 257 cases |
| `results_analysis.py` | Report tables and statistics from `results/` |
| `figures.py` | Report figures |
| `demo.py` | The three priors on the sample cases |
| `export_cases.py` | Rebuilds and saves the sample cases |
| `utils.py` | Data loading, label and region conversion, metrics (Dice, NSD, boundary shift) |
| `config.yaml` | All paths and settings |
| `environment.yml` | Conda environment for the post-hoc pipeline |
| `hpc/` | Cluster scripts for retraining the two nnU-Net branches |

## Methods compared

| Name in the code | In the report |
|------------------|---------------|
| `single_best` | (i) Best single network |
| `mean_argmax` | (ii) Original ensemble (our MICCAI submission) |
| `mean_threshold` | (iii) Mean + 0.5 threshold |
| `labelwise_2023` | (iv) Label-wise thresholds |
| `learned` | (v) Learned fusion |
| `learned_tv` | (vi) + Plain TV, W = λ |
| `learned_tv_edge` | (vii) + Edge TV, W = λg |
| `learned_tv_adaptive` | (viii) + Edge + margin TV (ours), W = λgh |

## Acknowledgements and Collaboration

Huge thanks to Len Luong for his expert advice and my amazing colleagues at the IMICS Lab at SickKids and Dr. Farzad Khalvati for his advice on segmentation literature! Thank you to Dr. David B. Lindell for an amazing semester and great lectures. DISCLAIMER: Claude was used to organize and format the structure of the HPC cluster batch scripts for training and pre-processing datasets as well as some help with understanding and walking through the optimizer math, minor debugging, and breaking down some literature. The header comment organization was also suggested by Claude yet the full code implementation and function headers were done by me. Report write-up was also done by me.
| `learned_prune` | (ix) + Whole-fragment test |
| `mean_tv_adaptive` | (x) Original ensemble + ours |
