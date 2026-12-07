# Pre-registered analysis plan – experiment E6 (order-aware architectures)

7 Dec 2026 · Syed Muhammad Madni Raza Ali

This plan adds one experiment to the shortcut experiments E1–E5.
- The E1–E4 plan was made public in commit 0ed3a75 (24 Nov 2026).
- The E5 plan was made public in commit c0853f9 (25 Nov 2026).

- **When this plan was written:** after the results of E1–E5 were known. The E5 plan stated that E5 was the last
  experiment on this question before the paper was first submitted. That submission took place on 2 December 2026,
  and this plan was written afterwards.
- **Time stamp:** before E6 is run, this plan and its code are made public on GitHub. The commit link and its UTC time
  are recorded in `results/shortcut_e6/REGISTRATION_E6.md`.
- **Earlier work is not changed:** E1–E5, their code and their analyses stay as they are.
- **Deviations:** every later change is logged in `results/shortcut_e6/DEVIATIONS.md` with its date and reason, and
  is reported in the paper.

## 1. Why this experiment

- **What E1–E5 used:** one network. It has no positional encoding and averages over time, so it registers how much
  of the input is padding, but not where the padding starts.
- **What E1–E5 found:**
  - A network given only where each recording ends separated newborns with and without acidemia (E1).
  - No network trained on real signal relied on the end of the recording (E2, E5).
- **The open limitation:** the paper stated that architectures able to locate the end directly may use the shortcut
  more easily. E6 tests this.

**Q6:** Do two order-aware architectures, (a) the same network with positional encoding and (b) a recurrent network,
(1) extract more outcome information from the envelope alone than the original network, and (2) rely on the end of
the recording when trained on real signal with a plainly marked end?

## 2. What is already known before this registration

All 487 labelled recordings (40 with acidemia):

| Item | Value |
|---|---|
| Recording length alone | AUC 0.675 (95% CI 0.590–0.754) |
| E1, envelope only (F2), original network | AUC 0.634 (0.546–0.714); AAUC (tertiles) 0.527; AUC − AAUC 0.107 (0.047–0.169) |
| E2, F1 vs F1-x | AUC 0.695 vs 0.731; ΔAUC −0.036 (−0.059 to −0.013) |
| E5, F5 vs F5-x (early stopping on validation loss) | AUC 0.749 vs 0.726; ΔAUC 0.024 (−0.031 to 0.076), p 0.378; AUC − AAUC for F5 0.025 (−0.015 to 0.067) |
| E5, sensitivity cohort (474, 33 with acidemia) | ΔAUC 0.052 (0.006 to 0.096), p 0.025 |
| E5, post hoc Spearman ρ (prediction vs recording length) | F5 0.40; F5-x 0.07 |

## 3. Unchanged from E5

- **Cohorts:**
  - Main cohort: all 487 labelled recordings (40 with acidemia).
  - Sensitivity cohort: the primary cohort at 60 min (474, 33 with acidemia).
- **Folds:** the same fixed folds from `results/revision/splits/splits_unfiltered_t60.csv`. Stratified 5-fold
  cross-validation split by recording, repeated 3 times. Each recording is one patient, so no patient appears in both
  training and test.
- **Inner split:** the same inner split for validation (80/20, as in E1–E5).
- **Input formats:** F2 (envelope only), F5 (plain end) and F5-x (end hidden), built by the registered functions in
  `src/shortcut/inputs.py` and `src/shortcut/inputs_e5.py`, without any change.
- **Training:**
  - AdamW, learning rate 5 × 10⁻⁴, weight decay 10⁻⁴, batch 32, at most 40 epochs, patience 8.
  - Class-weighted binary cross-entropy, with the positive-class weight from the inner training split.
  - Early stopping on the lowest validation loss, with those weights restored (as in E5). No hyperparameter tuning.
- **Standardisation:** per channel on the inner training split, over all time steps, as in E1–E5.
- **Seeds and averaging:** seeds 42–46 with the same seed rule. Out-of-fold predictions are averaged over the 5 seeds
  and the 3 repeats, giving 75 networks per training condition.

## 4. The two architectures (the only change)

Both architectures keep the registered convolutional front end and the registered head. Only the middle part
changes.

- **Front end:** 3 Conv1D layers (32/64/64 filters, kernels 7/5/3), batch normalisation and ReLU, max-pooling after
  the first two layers. A 5400-step input becomes about 1350 steps × 64 features.
- **Head:** the same two-layer head as the original network. Its input width follows from the pooled feature size.

| | Original (E1–E5) | **A1: Transformer + PE** | **A2: BiGRU** |
|---|---|---|---|
| Middle part | 1 transformer encoder layer (d 64, 4 heads, FFN 256, GELU, dropout 0.3) | Identical, with fixed sinusoidal positional encoding (Vaswani et al. 2017) added to the front-end output before the transformer layer | One bidirectional GRU layer, hidden size 64 per direction |
| Summary over time | Mean over time | Mean over time (unchanged) | Concatenation of the last forward hidden state (after the final time step) and the last backward hidden state (after the first time step), giving 128 features |
| Can locate the end? | No (no order information) | Yes: each step carries its absolute position | Yes: the forward state is read after the padding, so it can count the padding |

- **A1** differs from the E5 network in one thing only, the positional encoding.
- **A2** replaces the transformer layer with a recurrent layer.
- **Parameter counts** of both architectures are computed by the code and reported. No architecture setting is
  tuned.

## 5. Training conditions and primary tests

Each architecture is trained in two conditions: 2 architectures × 2 conditions × 75 networks = 300 fits.

| Condition | Train on | Evaluate on | Primary outcome | Hypothesis |
|---|---|---|---|---|
| **E6-env-A1**, **E6-env-A2** | F2 | F2 | AUC (all 487) | AUC > 0.5 |
| **E6-end-A1**, **E6-end-A2** | F5 | F5 and F5-x | Paired ΔAUC = AUC(F5) − AUC(F5-x) (all 487) | ΔAUC > 0 |

**Tests:**
- **Envelope conditions:** a two-sided z-test against an AUC of 0.5 using the DeLong variance.
- **End conditions:** a paired two-sided DeLong test, with a paired stratified bootstrap 95% CI (2000 resamples, same
  bootstrap seed as E1–E5).
- **AUC CIs:** 2000 stratified bootstrap resamples (percentile).

**Multiplicity:**
- The four primary tests form one family, the E6 family, with Holm correction applied within each cohort.
- The p-values of E1–E5 are not recomputed.

## 6. Secondary analyses (descriptive, all pre-registered)

1. **AAUC.** AUC, AAUC and AUC − AAUC (Janes–Pepe) with paired bootstrap CIs, for every condition and evaluation
   format.
   - Strata: tertiles of recording length, with the same cut-points as E4 (70 and 75 min, from all 487 recordings,
     without the outcome). Quintiles are a robustness check.
2. **Envelope compared with earlier results.** For each architecture:
   - AUC(F2, A) − AUC(F2, E1 network), with a paired bootstrap CI;
   - AUC(F2, A) − 0.675, the AUC of recording length alone (descriptive).
   - The E1 network used early stopping on validation PR-AUC, so this comparison mixes architecture and stopping rule.
3. **End compared with E5.** For each architecture, AUC(F5, A) − AUC(F5, E5) and AUC(F5-x, A) − AUC(F5-x, E5), with
   paired bootstrap CIs.
4. **Size of the shift:** mean |p(F5) − p(F5-x)| in the end conditions.
5. **Dependence on recording length:**
   - Spearman ρ between each recording's averaged prediction and its recording length, for every condition and format;
   - also among the 447 newborns without acidemia.
   - (This analysis was post hoc in E5; it is pre-registered here.)
6. **Training summary:** for every condition, the median and range of the selected epoch and the number of fits
   stopped at epoch 1, shown next to E1 and E5.
7. **Sensitivity cohort:** the primary tests (with Holm correction within this cohort) and items 1, 4 and 5 are
   repeated in the sensitivity cohort, using the same predictions and no retraining.
8. **No occlusion analysis.**

## 7. Interpretation rules (fixed now)

- **Each primary test:**
  - Supported only if the Holm-adjusted p < 0.05 and the estimate lies in the stated direction.
  - If the adjusted p < 0.05 and the estimate lies in the opposite direction, it is reported as such.
  - Otherwise we report "no evidence", with the estimate and its CI.
- **Envelope conditions:**
  - A supported test means that architecture can read outcome information from where the recording ends.
  - Whether it reads **more** than the original network is judged only from secondary item 2. We say "more" only if
    the 95% CI of AUC(F2, A) − AUC(F2, E1 network) lies above 0.
- **End conditions (same rule as E5).** We say that an architecture relies on the end of the recording only if:
  - (i) its primary end test is supported, **and**
  - (ii) the 95% CI of AUC − AAUC for F5 (tertiles) lies above 0.

  If only (i) holds, we say that the AUC fell when the end was hidden, but that this cannot be separated from the
  effect of an unfamiliar input.
- **Neither architecture relies on the end:** we say that, across three architectures (the original, A1 and A2), we
  found no evidence that networks trained on real signal relied on the end of the recording.
- **Either architecture relies on the end:** we say that an order-aware architecture used the shortcut, and the paper's
  main conclusion changes accordingly.
- **Reporting:** E6 is reported in full, whatever its result, together with E1–E5.

## 8. Registration, outputs and checks

**Files in the public time-stamp commit (before any E6 fit):**
- `results/shortcut_e6/PREREGISTRATION_E6.md`
- `results/shortcut_e6/.gitignore`
- `src/shortcut/models_e6.py`
- `src/shortcut/run_e6.py`
- `src/shortcut/analyze_e6.py`
- `tests/test_e6_models.py`

**Files that stay unchanged:** the registered files of commits 0ed3a75 and c0853f9.

**Outputs:** go to `results/shortcut_e6/`. Record-level files (predictions, cohort, logs, progress) are never
committed.

**Validation checks in the analysis (fail if any fails):**
- **Recomputed earlier AUCs:**
  - E1 AUC(F2) = 0.634;
  - E5 AUC(F5) = 0.749 and AUC(F5-x) = 0.726.
  - Each to ±0.0005, from the stored predictions.
- **Prediction counts:** every recording has 15 outer-test predictions per condition and format.
- **No non-finite values.**
- **Cohort:** equal to `results/shortcut/cohort.csv`.

**Reporting:** TRIPOD+AI. Every number in the paper comes from the result files.
