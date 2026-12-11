"""Statistics for pre-registered experiment E7 (results/e7/PREREGISTRATION_E7.md, sections 5-6).

    python -m src.e7.analyze_e7

Inputs (record-level, git-ignored), written by the adapters (src/e7/*_adapter.py):
  results/e7/runs/ctg_leadtime/predictions_ctg_leadtime.csv   record_id, y, length_min, repeat, p_delivery, p_start
  results/e7/runs/ctg_rp_pc/predictions_ctg_rp_pc.csv         record_id, fname, fold, y, p_late, p_early, length_min
Per pipeline (definitions fixed in results/e7/ADAPTERS.md before any run):
  item 5  segment/image/repeat predictions are averaged per recording before any analysis;
  item 1  reproduced AUC with 95% CI (2000 stratified bootstrap resamples) next to the published value;
  item 2  AUC - AAUC (Janes-Pepe) with paired bootstrap 95% CI, length tertiles recomputed from the pipeline's own
          cohort without the outcome (the pipelines' cohorts are not the 487-recording cohort); quintiles robustness;
  item 3  Spearman rho between the per-recording prediction and recording length, all recordings and those without
          the outcome;
  item 4  end-related test (b): paired DeLong AUC(delivery-anchored input) vs AUC(start-anchored input);
          p-values Holm-corrected across pipelines.
Interpretation (section 6) is written into conclusions.csv with the plan's wording.
Reuses registered code by import: aauc_with_ci (src/shortcut/analyze.py), delong_test, auc_pr_ci, paired_delta_ci,
holm (BOOT_ITERS = 2000, SEED as in E1-E6).
Writes results/e7/analysis/: reproduction.csv, aauc.csv, spearman.csv, end_test.csv, conclusions.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.analysis.significance import delong_test
from src.revision.stats_utils import BOOT_ITERS, SEED, auc_pr_ci, holm, paired_delta_ci
from src.shortcut.analyze import aauc_with_ci

RUNS, OUT = Path("results/e7/runs"), Path("results/e7/analysis")
PIPELINES = {
    "ctg_leadtime": {"file": RUNS / "ctg_leadtime/predictions_ctg_leadtime.csv", "delivery": "p_delivery",
                     "start": "p_start", "published_auc": "0.636 (0.561-0.711)",
                     "published_source": "Kutlu 2026, Table III(b): random forest, physiological features (61), "
                                         "lead time 0 min"},
    "ctg_rp_pc": {"file": RUNS / "ctg_rp_pc/predictions_ctg_rp_pc.csv", "delivery": "p_late", "start": "p_early",
                  "published_auc": "not reported",
                  "published_source": "Coimbra et al. 2025 report Se 61.98% +- 10.9 and Sp 63.58% +- 11.2 "
                                      "(recurrence plot, mean over folds); no AUC"},
}
ALPHA = 0.05


def per_record(df, cols):
    g = df.groupby("record_id").agg(y=("y", "first"), length_min=("length_min", "first"),
                                    **{c: (c, "mean") for c in cols}, n_pred=(cols[0], "size"))
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep_rows, aauc_rows, sp_rows, end_rows, recs = [], [], [], [], {}
    for name, cfg in PIPELINES.items():
        if not cfg["file"].exists():
            print(f"[skip] {name}: {cfg['file']} not found")
            continue
        raw = pd.read_csv(cfg["file"], dtype={"record_id": str})
        if not np.isfinite(raw[[cfg["delivery"], cfg["start"]]].to_numpy(float)).all():
            raise SystemExit(f"{name}: non-finite predictions")
        r = per_record(raw, [cfg["delivery"], cfg["start"]])
        recs[name] = r
        y, L = r.y.to_numpy(int), r.length_min.to_numpy(float)
        pd_, ps = r[cfg["delivery"]].to_numpy(float), r[cfg["start"]].to_numpy(float)
        # item 1
        ci = auc_pr_ci(y, pd_, BOOT_ITERS, SEED)
        row = {"pipeline": name, "n_recordings": len(y), "n_outcome": int(y.sum()),
               "predictions_per_recording": f"{int(r.n_pred.min())}-{int(r.n_pred.max())}",
               "reproduced_auc": ci["roc_auc"], "auc_ci_low": ci["roc_auc_ci_low"], "auc_ci_high": ci["roc_auc_ci_high"],
               "published_auc": cfg["published_auc"], "published_source": cfg["published_source"]}
        if name == "ctg_rp_pc":   # published metric is Se/Sp at the model's decision rule (argmax, i.e. 0.5)
            yhat = (raw[cfg["delivery"]] > 0.5).astype(int)
            fold_se = raw.assign(h=yhat).groupby("fold").apply(lambda g: (g.h[g.y == 1] == 1).mean())
            fold_sp = raw.assign(h=yhat).groupby("fold").apply(lambda g: (g.h[g.y == 0] == 0).mean())
            row.update({"reproduced_se_mean_over_folds_image_level": fold_se.mean(),
                        "reproduced_se_sd": fold_se.std(ddof=1),
                        "reproduced_sp_mean_over_folds_image_level": fold_sp.mean(),
                        "reproduced_sp_sd": fold_sp.std(ddof=1)})
        rep_rows.append(row)
        # item 2: tertiles/quintiles of this cohort's recording lengths, without the outcome
        tert = np.quantile(L, [1 / 3, 2 / 3]); quint = np.quantile(L, [0.2, 0.4, 0.6, 0.8])
        res = {}
        for label, cuts in (("tertiles (primary)", tert), ("quintiles (robustness)", quint)):
            strata = np.digitize(L, cuts)
            a = aauc_with_ci(y, pd_, strata, BOOT_ITERS, SEED)
            res[label] = a
            aauc_rows.append({"pipeline": name, "strata": label, "cut_points_min": ", ".join(f"{c:g}" for c in cuts),
                              "n_strata_with_both_classes": int(sum(((strata == s) & (y == 1)).any() and
                                                                    ((strata == s) & (y == 0)).any()
                                                                    for s in np.unique(strata))), **a})
        # item 3
        for subset, m in (("all", np.ones(len(y), bool)), ("without outcome", y == 0)):
            sp_rows.append({"pipeline": name, "subset": subset, "n": int(m.sum()),
                            "spearman_rho": float(spearmanr(pd_[m], L[m]).statistic)})
        # item 4 (b)
        dl = delong_test(y, pd_, ps)
        dci = paired_delta_ci(y, pd_, ps, BOOT_ITERS, SEED)
        end_rows.append({"pipeline": name, "test": "(b) window anchored to delivery vs first N min of the recording",
                         "auc_delivery_anchored": dl["auc_a"], "auc_start_anchored": dl["auc_b"],
                         "delta_auc": dl["auc_diff"], "ci_low": dci["delta_ci_low"], "ci_high": dci["delta_ci_high"],
                         "p_value": dl["p_value"],
                         "tertile_ci_above_0": bool(res["tertiles (primary)"]["diff_ci_low"] > 0),
                         "quintile_ci_above_0": bool(res["quintiles (robustness)"]["diff_ci_low"] > 0)})
    if end_rows:
        for row, h in zip(end_rows, holm([r["p_value"] for r in end_rows])):
            row["holm_p"] = h
    conc = []
    for row in end_rows:
        length_part = row["tertile_ci_above_0"]
        robust = row["quintile_ci_above_0"]
        end_dep = bool(row["holm_p"] < ALPHA and row["delta_auc"] > 0)
        txt = []
        txt.append(("the pipeline's discrimination has a length-related part" + ("" if robust else " (not robust)"))
                   if length_part else "no evidence of a length-related part (95% CI of AUC - AAUC includes 0)")
        txt.append("its performance depended on the delivery-anchored input; an unfamiliar input may explain part "
                   "of this" if end_dep else "no evidence that its performance depended on the delivery-anchored input")
        txt.append("the pipeline uses the shortcut" if (end_dep and length_part)
                   else "the pipeline is not shown to use the shortcut")
        conc.append({"pipeline": row["pipeline"], "length_related_part": length_part,
                     "length_related_part_robust_to_quintiles": robust, "end_dependence_holm_p_lt_0.05": end_dep,
                     "uses_shortcut": bool(end_dep and length_part), "conclusion": "; ".join(txt)})
    for nm, df in (("reproduction", rep_rows), ("aauc", aauc_rows), ("spearman", sp_rows), ("end_test", end_rows),
                   ("conclusions", conc)):
        pd.DataFrame(df).to_csv(OUT / f"{nm}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        for nm, df in (("reproduction", rep_rows), ("end_test", end_rows), ("conclusions", conc)):
            print(nm); print(pd.DataFrame(df).to_string())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
