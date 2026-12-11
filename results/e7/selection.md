# E7 selection of published pipelines

Plan: `results/e7/PREREGISTRATION_E7.md` (public commit 6c41497), sections 2 (eligibility) and 3 (selection).
Adapters and test definitions: `results/e7/ADAPTERS.md`.

**The selection used the provisional (AI-only) list of included studies**
(`review/provisional/included_studies_provisional.csv`, 41 studies, made before any human screening or verification).
Human screening may change that list; any change to the candidate set will be reported, and E7 will not be re-selected
after its runs.

## Candidates

Every included study whose full text gives a code link (review field `code_url`) is a candidate. There are five.

| # | Study (review id) | Code | Licence | Rule 1 included | Rule 2 code + licence | Rule 3 trains on CTU-UHB, pH label | Rule 4 per-recording prediction | Eligible |
|---|---|---|---|---|---|---|---|---|
| 1 | McCoy et al., AJOG (europepmc:MED:38663662) | github.com/cavalab/ai-efm, commit cdf940f | GPL-3.0 | yes | yes | **no** | yes | **no** |
| 2 | Imai Aldeia et al. 2026, preprint (europepmc:PPR:PPR1328379) | github.com/cavalab/deep-tte-intrapartum-fetal-monitoring, commit c00ed2d | none found | yes | **no** | **no** | yes | **no** |
| 3 | Kong et al. 2025, Sci Rep (pubmed:41188245) | github.com/lingping-fuzzy/CTG-classification, commit 81cd09a | none found | yes | **no** | not checked | not checked | **no** |
| 4 | Kutlu 2026, BAJECE (openalex_citing:W7223913710) | github.com/huseyinKutlu/ctg-leadtime, commit b486c0a | MIT | yes | yes | yes (pH < 7.20) | yes | **yes** |
| 5 | Coimbra et al. 2025, SBCAS (openalex_citing:W4411170236) | github.com/andrecoimbra/CTG-RP-PC, commit ea5def1 | MIT | yes | yes | yes (pH < 7.15) | yes (three images per recording, averaged) | **yes** |

Reasons for the three that are not eligible:
1. **ai-efm.** The published model is trained on a private development cohort. CTU-UHB is used only for external
   validation: directly, and after fine-tuning that model on 50% of CTU-UHB. The repository's README says the private
   cohort is needed and releases no trained model, so neither published CTU-UHB result can be re-run. Training the
   architecture from scratch on CTU-UHB (the README's example command) is not the published pipeline (plan section 4:
   no change to the training data or model). Rule 3 fails.
2. **deep-tte.** The README states: "The private study cohort, trained checkpoints, and final selection artifacts are
   deliberately not included." The models are trained on the private cohort and applied to CTU-UHB as external data
   (rule 3 fails). The repository has no licence file and no licence statement (rule 2 fails).
3. **CTG-classification.** The paper announces the code at the authors' GitHub user page; the repository found there has
   no licence file and no licence statement, so research use is not granted (rule 2 fails). Rules 3 and 4 were not
   checked further.

Rule 5 (1-fold smoke run, full run ≤ 12 GPU-hours on the RTX 3050 Laptop GPU, missing pieces limited to the allowed
modifications) for the two candidates that pass rules 1-4:
- **ctg-leadtime:** scripts 02-04 in full and script 05 with its own `--screen --quick` options took 16 s, 9 s, 877 s
  and 197 s (`results/e7/runs/ctg_leadtime/smoke_info.json`). The pipeline uses scikit-learn and xgboost on the CPU
  only, so it needs 0 GPU-hours. Missing pieces: data and output paths, and an environment without `torch` and
  `python-docx` (not imported by scripts 02-05). Passes.
- **CTG-RP-PC:** image generation (210 recordings after `balance_files`; 630 recurrence plots) and the first of the 10 folds took 62.1 s and 259.5 s on the CPU (torch 2.1.2+cpu; `results/e7/runs/ctg_rp_pc/run_info_smoke.json`), so the full run needs about 45 min and 0 GPU-hours. Missing pieces: data paths, fixed seeds, and library versions (fastai 2.7.13, numpy < 2, fastdownload 0.0.7, others as pinned in the repository). Passes.

## Ranking and selection

OpenAlex citation counts on the selection date (queried 2026-12-11 11:32 UTC; responses saved in
`results/e7/selection_openalex/`; the same counts, 0 and 0, were seen for the two eligible studies on 2026-12-07):

| Eligible pipeline | OpenAlex work | Publication date (OpenAlex) | Citations |
|---|---|---|---|
| ctg-leadtime (Kutlu 2026) | W7223913710 | 2026-10-27 | 0 |
| CTG-RP-PC (Coimbra et al. 2025) | W4411170236 | 2025-06-09 | 0 |

The counts tie, so the more recent study ranks first: **1. ctg-leadtime, 2. CTG-RP-PC.** The plan re-runs the top two,
so **both are selected.** (For completeness, the not-eligible candidates have 55 (ai-efm, W4395084382), 0 (deep-tte,
W7214474959) and 5 (CTG-classification, W4415884636) citations; they do not enter the ranking.)

Third-party code is cloned into `results/e7/third_party/<name>/` (git-ignored), each pipeline in its own virtual
environment there, and is not copied into this repository.
