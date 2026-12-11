# E7 adapters and end-related test definitions (fixed before any E7 run)

Plan: `results/e7/PREREGISTRATION_E7.md` (public commit 6c41497). Selection: `results/e7/selection.md`. This file, the
adapters (`src/e7/ctg_leadtime_adapter.py`, `src/e7/ctg_rp_pc_adapter.py`) and the analysis (`src/e7/analyze_e7.py`)
are made public before either selected pipeline is run in full. Third-party code is cloned into
`results/e7/third_party/<name>/` (git-ignored), installed in its own virtual environment there, and is not copied into
this repository. The project's main environment is not changed.

## Common to both pipelines

- **Data:** CTU-UHB Intrapartum CTG Database v1.0.0 (PhysioNet), the local copy in `data/raw/ctu-uhb-ctgdb`
  (552 `.hea`/`.dat` pairs), passed to the pipelines as a path (allowed: data paths).
- **Aggregation (plan 5.5):** predictions are averaged per recording (over repeats, folds or images) before any
  analysis.
- **Analyses (plan 5.1-5.4, `src/e7/analyze_e7.py`):** reproduced AUC with 95% CI (2000 stratified bootstrap
  resamples) next to the published value; AUC − AAUC (Janes–Pepe) with paired bootstrap CI, length tertiles recomputed
  from the pipeline's own cohort without the outcome (neither cohort is the 487-recording cohort), quintiles as
  robustness; Spearman ρ between per-recording prediction and recording length (all, and without the outcome);
  end-related test with a paired two-sided DeLong test, p-values Holm-corrected across the two pipelines.
- **Recording length:** `sig_len / 4 / 60` minutes from the `.hea` header.
- **Interpretation:** plan section 6 wording only (written by `analyze_e7.py` into `conclusions.csv`).

## 1. ctg-leadtime (Kutlu 2026; github.com/huseyinKutlu/ctg-leadtime, commit b486c0a, MIT)

- **Published pipeline re-run:** scripts `02_inventory.py`, `03_build_cohort.py`, `04_features.py`,
  `05_model_benchmark.py`, unchanged, with their default parameters; data and output paths on their own command lines.
  `01_download_ctu_uhb.py` is not run (the same PhysioNet files are already local).
- **Cohort and outcome (published):** balanced panel A (all four 15-min windows usable); acidemia pH < 7.20; record-level
  RepeatedStratifiedKFold 5 × 3, seed 42; nested RandomizedSearchCV (15 iterations, inner 3-fold CV).
- **Analysed configuration (fixed now):** the paper's headline model — random forest, physiological feature set
  (SIG_PHYS, 61 features), window W-15 = the last 15 min of the recording (lead time 0 min). Published AUROC
  0.636 (95% CI 0.561–0.711), Table III(b). Per-recording prediction = mean of the 3 repeats' out-of-fold
  predictions (as in the script's T15).
- **Retaining fitted models:** the adapter re-fits this one cell with the script's own `build_models`,
  `make_pipeline`, folds and search settings and keeps each fold's fitted model (allowed: saving out-of-fold
  predictions and record identifiers). It stops unless its AUROC equals the script's own T15 value for the cell.
- **Modifications:** data/output paths; environment: `requirements.txt` without `torch` and `python-docx` (not
  imported by scripts 02-05); no change to model, features, windows, preprocessing, hyperparameters or outcome.
- **End-related test:** padding: **no** (the script uses fixed 15-min windows inside the recording and excludes
  unusable windows; nothing is padded) → (a) not applicable. Window anchored to delivery: **yes** (W-15 ends at the
  end of the recording) → **(b)**: the fitted W-15 models predict the **first 15 min** of the same recordings
  (samples 0–3599 at 4 Hz), cleaned with the script's `clean_fhr` and featurised with its `extract(…, 2.0)`, as the
  script does for every window; a first window is never excluded (all recordings are longer than 15 min).
- **Smoke run (eligibility rule 5):** scripts 02-04 in full and 05 with the script's own `--screen --quick` options
  (timing only; the script states such results must not be reported). CPU only.

## 2. CTG-RP-PC (Coimbra et al. 2025, SBCAS; github.com/andrecoimbra/CTG-RP-PC, commit ea5def1, MIT)

- **Published pipeline re-run:** notebook `CTG_Train_Models.ipynb`, sections "Generate Recurrence Plots and
  Datasets" and "CNN - RP" (the paper's main configuration; the Poincaré-plot section is not run): `balance_files`
  with `random.seed(123)`; recurrence plots of the **last valid 15 min** (`policy='late_valid'`, d = 2, τ = 1,
  percentages 1/3/10, `cmap='binary'`, `n_dec=4`; three images per recording); labels with `random.seed(1234)`,
  threshold pH 7.15; 10-fold `KFold(shuffle=True, random_state=42)` over recordings; `ModelArticle` (input 64 × 64),
  `fine_tune(10)`, batch size 64. The notebook's own cells (imports, `ModelArticle`, `get_dataloaders`) are executed
  from the cloned notebook file.
- **Outcome coding:** the notebook labels pH ≥ 7.15 as 1; the acidemia score is the probability of label 0
  (pH < 7.15). Per-recording prediction = mean over the recording's three images.
- **Published comparator:** no AUC is reported (`not reported`); the paper reports Se 61.98% ± 10.9 and
  Sp 63.58% ± 11.2 (mean over folds). These are shown next to the reproduced Se and Sp at the model's own decision
  rule (argmax = probability 0.5, image level, mean ± SD over folds), as the notebook computes them.
- **Modifications:** data paths (`/content/...` → a copy of `data/raw/ctu-uhb-ctgdb` under
  `results/e7/runs/ctg_rp_pc/`, because `balance_files` deletes files from the directory it is given); fixed random
  seeds (`fastai.set_seed(42 + fold, reproducible=True)` before each fold; the notebook sets none); environment:
  fastai 2.7.13 (the version the README names), torch 2.1.2 (CPU build; the CUDA 12.1 build could not be downloaded intact over this network, and the CPU run is fast enough) and numpy < 2 (torch 2.1 requires it; the
  repository's `requirements.txt` pins numpy 2.2.5 and omits fastai and torch, which Colab provides), and
  fastdownload 0.0.7 (fastdownload 0.0.8 and later, released in 2026, import the Unix-only module `fcntl` and stop
  fastai from importing on Windows; 0.0.7 is from 2022, before fastai 2.7.13); every other package at the exact
  version pinned in the repository's `requirements.txt` (installed with `--no-deps`; `pip check` reports no broken
  requirements; full list in `results/e7/third_party/CTG-RP-PC_pip_freeze.txt`, git-ignored); saving
  per-image predictions with record identifiers. Known environment difference: `balance_files` shuffles the
  `os.listdir()` order, which is alphabetical on Windows and unspecified on the authors' Colab.
- **End-related test:** padding: **no** (valid segments are concatenated up to 15 min; nothing is padded) → (a) not
  applicable. Window anchored to delivery: **yes** (`late_valid` takes the valid segments closest to the end of the
  recording) → **(b)**: the fitted models predict recurrence plots made by the same function and parameters from the
  **first valid 15 min** (`policy='early_valid'`) of the same recordings.
- **Smoke run (eligibility rule 5):** the full image generation and the first of the 10 folds. Run on the CPU (torch 2.1.2+cpu): 210 balanced recordings, 630 images; images 62.1 s, fold 1 259.5 s, total 321.6 s (`results/e7/runs/ctg_rp_pc/run_info_smoke.json`). The full run (10 folds) is therefore about 45 min on the CPU and uses 0 GPU-hours. The full run uses the same CPU environment.
