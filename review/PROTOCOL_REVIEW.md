# Protocol – methodological review of prediction studies on the CTU-UHB database

7 Dec 2026 · Syed Muhammad Madni Raza Ali

- **When this protocol was written:** before any search. The search starts only after this protocol has been made
  public in the same GitHub commit as the E6 plan. The commit link and UTC time are recorded in
  `review/REGISTRATION_REVIEW.md`.
- **The earlier review:** the first version of the paper used a targeted review of 14 studies, done by one author.
  This systematic review replaces it.
- **Deviations:** every change after registration is logged in `review/DEVIATIONS.md` with its date and reason.

## 1. Question

In studies that predict a fetal or neonatal outcome from CTU-UHB recordings:
1. How is the analysed window placed relative to delivery?
2. How are gaps filled and inputs padded?
3. How are data split?
4. What discrimination is reported, compared with what the input format alone can reach on this database? The
   format alone reaches an AUC of 0.634 (envelope network); recording length alone reaches 0.675.

## 2. Eligibility

**Include:**
- primary studies, published 2013 (database release) to the search date;
- peer-reviewed articles, conference papers or preprints;
- in any language with an English abstract;
- that train or evaluate a model predicting a fetal or neonatal outcome (any pH threshold, base deficit, Apgar, or a
  composite) from CTU-UHB CTG signals (FHR, with or without UC), alone or with clinical variables, and report at least
  one discrimination or classification metric on CTU-UHB data.

**Exclude:**
- reviews, editorials, theses and dissertations, and abstracts without a full text;
- studies that use CTU-UHB only for signal processing (FHR extraction, artefact removal, feature description) without
  outcome prediction;
- studies whose labels come only from an expert visual classification (e.g. FIGO categories) with no pH-based or
  neonatal outcome;
- duplicate reports of the same model. The most complete report is kept, and the others are linked to it.

**Preprints:** included and flagged. When a preprint and its peer-reviewed version both exist, the peer-reviewed one is
kept.

## 3. Information sources and search

The search date is fixed in `review/search_log.md`. Every query is stored in machine-readable form with its run time
and the number of hits.

| Source | How searched | Query |
|---|---|---|
| PubMed | E-utilities API | `("CTU-UHB"[tiab] OR "CTU UHB"[tiab] OR "ctu-uhb-ctgdb" OR ("Czech Technical University"[tiab] AND "Brno"[tiab]) OR ("intrapartum"[tiab] AND "cardiotocograph*"[tiab] AND ("open access database"[tiab] OR "public database"[tiab] OR PhysioNet[tiab])))` |
| Europe PMC (includes medRxiv, bioRxiv and full-text search) | REST API | `"CTU-UHB" OR "CTU UHB" OR "ctu-uhb-ctgdb"`, full text |
| arXiv | API | `all:"CTU-UHB" OR all:"CTU UHB" OR (all:cardiotocography AND all:intrapartum)` |
| OpenAlex | API | (a) every work citing the database papers: Chudáček et al. 2014, *BMC Pregnancy Childbirth* 14:16, and the PhysioNet dataset record (doi:10.13026/C22013); (b) title/abstract search for "CTU-UHB" |
| Scopus and IEEE Xplore | Run by the authors through university access, exported as CSV/RIS | `TITLE-ABS-KEY("CTU-UHB" OR "CTU UHB" OR ("intrapartum" AND "cardiotocograph*" AND ("database" OR "dataset")))`; IEEE: `("All Metadata":"CTU-UHB") OR ("All Metadata":"CTU UHB") OR (("All Metadata":cardiotocography) AND ("All Metadata":intrapartum))` |
| Citation chasing | — | Backward and forward, from all included studies and from the reviews Georgieva 2019, O'Sullivan 2021, Aeberhard 2023 and Lamminaho 2026 (*Informatics in Medicine Unlocked* 65:101791) |

## 4. Screening and selection

1. **Deduplication:** by DOI, then by normalised title and year. Every removed record is logged.
2. **Screeners:** one human reviewer (S.M.M.R. Ali) and one AI screener (Claude, Anthropic) screen independently.
   - **The AI screener goes first.** It uses only the eligibility criteria in Sect. 2 as its instructions. Its
     decisions (include / exclude / unsure, with a one-line reason) are saved, and their SHA-256 hash is recorded,
     before the human reviewer starts.
   - **The human reviewer screens blind** to the AI decisions.
3. **Title and abstract screening:** a record moves to full text if either screener includes it or marks it unsure.
4. **Full-text eligibility:**
   - Both screeners judge eligibility independently, in the same order: the AI screener first, its decisions saved and
     hashed, then the human reviewer blind to them.
   - Disagreements are resolved by the human reviewer after re-reading the full text, and the reason is recorded.
5. **Agreement:** agreement between the human and AI screeners is reported as Cohen's κ at both stages, together with
   the number of records each screener alone would have missed.
6. **PRISMA 2020:** a flow diagram with counts at every stage.

## 5. Data extraction

- **First extraction:** an AI assistant drafts the extraction for every included study. Each value comes with a
  verbatim quote and its location (page, section, table or figure) in the source. A value without a quote is entered
  as "not reported".
- **Verification:** the human reviewer checks every drafted value against the source, corrects it where needed, and
  records each correction. The proportion of drafted values changed is reported for each field.
- **Repeat check:** at least 7 days after the first verification, the human reviewer extracts the key fields (★) again
  for a random 20% of the included studies (fixed seed), blind to the earlier entries. Agreement between the two
  passes is reported.

**Fields:**
1. Bibliographic data, peer-reviewed or preprint, and code link (★ code available: yes/no, with URL).
2. ★ Outcome definition: pH threshold, or another outcome. Number of recordings used, and number of positives.
3. Exclusions applied (e.g. caesarean deliveries, second stage, signal quality).
4. ★ **Window position:**
   - anchored to delivery (last N min);
   - anchored to the end of the first stage;
   - anchored to the start of the recording;
   - whole recording;
   - unclear.
   Also record the window length, and whether second-stage signal is included (yes/no/unclear).
5. ★ **Padding** to a fixed length (yes/no/unclear, and the padding value), and whether the model is order-aware
   (positional encoding, recurrence, flattening).
6. **Gap filling:** method, maximum gap, and whether filling was done before or after the window was cut.
7. ★ **Split level:**
   - by recording (patient);
   - by segment, with segments of one recording possibly in both training and test;
   - unclear.
   Also record the validation design (CV, hold-out or external), and whether oversampling or augmentation was done
   before the split.
8. **Model selection and tuning:** on a separate validation set, on the test folds, or unclear.
9. ★ **Reported metrics:**
   - AUC (with CI if given) for each outcome threshold;
   - accuracy, sensitivity and specificity;
   - the value the authors present as their main result.
10. Whether recording length, second-stage duration or time to delivery is discussed as a possible confounder.

## 6. Analyses (descriptive, pre-registered)

- **R1, window position:** number and percentage of studies in each window-position category (field 4), and among
  them, those that include second-stage signal.
- **R2, reported AUCs against reference levels:**
  - Every reported AUC for a pH-based outcome on CTU-UHB is plotted by year and threshold. The figure shows:
    - the band between the envelope-only AUC (0.634) and the AUC of recording length alone (0.675);
    - the range of leak-free AUCs at 60 min from our earlier analysis (0.70–0.74);
    - window position (R1) as the marker type.
  - **Primary set:** pH < 7.05 (or ≤ 7.05). Other thresholds are shown separately.
  - **Counts:** we report the number (and percentage) of main reported AUCs that are ≤ 0.675, and the number within
    0.634–0.675.
  - Reference levels from the pH < 7.05 cohort are only approximate references for other thresholds; this is stated
    in the paper.
- **R3, accuracy-only studies:** reported accuracy is compared with the majority-class accuracy (1 − prevalence) for
  the cohort and threshold each study states.
- **R4, reporting of leakage-relevant items:** counts and percentages for fields 5–8 and 10, plus whether a CI was
  reported.
- **R5, code availability:** count and percentage.
- **No pooled meta-analysis:** designs and outcomes are too heterogeneous.
- **No quality score:** instead, a leakage-risk profile per study (fields 4–8), shown in a table.

## 7. Reporting

- **Guidance:** PRISMA 2020, adapted for a methodological review.
- **Disclosure:** the Methods state that there was one human reviewer, together with the AI screening and AI
  extraction drafts (Sect. 4 and 5). The Limitations state that there was no second human reviewer.
- **Public outputs:** search strings, logs, screening decisions, the extraction sheet with quotes, and the analysis
  code. Full texts of copyrighted papers are not shared.
