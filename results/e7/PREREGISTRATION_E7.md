# Pre-registered analysis plan – experiment E7 (re-running published CTU-UHB pipelines)

7 Dec 2026 · Syed Muhammad Madni Raza Ali

**How E7 is registered (two stages):**
1. **This plan** fixes the eligibility, selection, modification and analysis rules. It is made public in the same
   commit as the E6 plan and the review protocol, before the review search is run.
2. **The adapter code** for the selected pipelines, and the exact definition of each pipeline's end-related test, are
   made public in a second commit before any selected pipeline is run.

**Deviations** are logged in `results/e7/DEVIATIONS.md`.

## 1. Question

**Q7:** When published CTU-UHB pipelines are re-run as published:
- how much of their discrimination depends on recording length?
- does their reported performance depend on where the window or input meets the end of the recording?

## 2. Eligible pipelines

A pipeline is eligible if all of these hold:
1. It comes from a study included in the systematic review.
2. Its code is publicly available (linked from the paper or the authors' repository) and its licence allows research
   use.
3. It trains on CTU-UHB FHR signals (with or without UC and clinical variables) with a pH-based label.
4. It produces a prediction per recording, or per segment when every segment can be mapped to its recording.
5. A 1-fold smoke run shows the full run needs ≤ 12 GPU-hours on an NVIDIA RTX 3050 Laptop GPU (4 GB). Missing
   pieces must be limited to the allowed modifications (Sect. 4).

## 3. Selection

- **Ranking:** eligible pipelines are ranked by their OpenAlex citation count on the selection date. Ties go to the
  more recent study.
- **How many:** the top two are re-run.
- **Recording:** the full list, with the reason each pipeline was or was not eligible, is recorded in
  `results/e7/selection.md`.
- **If no pipeline is eligible:** we report this, with the reasons, as a finding on reproducibility.

## 4. Allowed modifications (no others)

- Data paths, file reading and environment fixes needed to run the code (library versions).
- Fixed random seeds. If the published code averages several seeds or runs, the same number is used.
- Saving out-of-fold predictions and record identifiers.
- Running the published split procedure as written. If the published split is not reproducible (no code or folds
  given), stratified 5-fold cross-validation by recording, repeated 3 times (seed 42), is used and recorded as a
  deviation from the original study.
- **No change** to the model, features, windows, preprocessing, hyperparameters or outcome definition.
- **No tuning.**

## 5. Analyses for each selected pipeline

1. **Reproduction:** reproduced AUC with a 95% CI (2000 stratified bootstrap resamples), next to the published AUC.
2. **Primary, length dependence:** AUC − AAUC (Janes–Pepe), with a paired bootstrap 95% CI.
   - **Strata:** tertiles of recording length. The cut-points are 70 and 75 min when the pipeline's cohort is the
     487-recording cohort; otherwise they are recomputed from that pipeline's cohort without using the outcome.
   - **Quintiles:** used as a robustness check.
3. **Length correlation:** Spearman ρ between the per-recording prediction and recording length, for all recordings
   and for those without the outcome.
4. **End-related test, defined before the run in the adapter commit, by this rule:**
   - **(a) Padding.** If the pipeline pads inputs past the end of the recording:
     - evaluate the trained models a second time with the padding replaced by the recording's own signal repeated from
       its start (the F-x rule);
     - compare with a paired DeLong test.
   - **(b) Window anchored to delivery.** If the pipeline uses a window anchored to delivery (last N min):
     - evaluate the trained models a second time on the first N min of the same recordings;
     - compare with a paired DeLong test;
     - recordings shorter than N min keep their only window.
   - **(c) Neither.** If neither applies, item 4 is not done.
   - **(d) Both.** If both apply, both are done.
5. **Aggregation:** segment-level predictions are averaged per recording before any analysis.

## 6. Interpretation rules (fixed now)

- **Length-related part:** the pipeline's discrimination has a length-related part if the 95% CI of AUC − AAUC
  (tertiles) lies above 0.
  - If this holds with tertiles but not with quintiles, we say "not robust".
- **End-related test (item 4):**
  - If the AUC is significantly lower (p < 0.05) on the hidden-end or start-anchored input, we report that its
    performance depended on the delivery-anchored input. We also state that an unfamiliar input may explain part of
    this.
  - We say the pipeline uses the shortcut only if **both** item 4 and the length-related part (item 2) hold.
- **Failed reproduction:** a reproduced AUC lower than the published one is reported as found. We do not try to close
  the gap.
- **Reporting:** every selected pipeline is reported, whatever its result.
- **Multiplicity:** at most two pipelines are re-run, so CIs are reported unadjusted, and the paper states this. The
  p-values of the end-related tests (item 4) are Holm-corrected across pipelines.

## 7. Outputs

- Results go to `results/e7/`.
- Record-level predictions and third-party code are not committed to our repository. Only adapters, logs of commands
  and aggregated results are committed.
- Third-party code is cited and used under its licence.
