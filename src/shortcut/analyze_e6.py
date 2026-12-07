"""Statistics for pre-registered experiment E6 (results/shortcut_e6/PREREGISTRATION_E6.md, sections 5-8).

    python -m src.shortcut.analyze_e6 [--dir results/shortcut_e6] [--smoke]

Reads <dir>/predictions.csv, <dir>/cohort.csv and <dir>/training_log.csv (written by run_e6.py) and, read-only, the
E1 predictions (results/shortcut/) and E5 predictions (results/shortcut_e5/). Reuses the registered code by import:
averaged, aauc_with_ci and single_auc_test (src/shortcut/analyze.py), delong_test (src/analysis/significance.py),
auc_pr_ci, paired_delta_ci and holm (src/revision/stats_utils.py) with the same BOOT_ITERS and SEED.

Writes <dir>/analysis/:
  auc.csv               ROC-AUC and PR-AUC with 95% CIs, every condition and evaluation format, both cohorts
  primary_tests.csv     the four primary tests per cohort, Holm within cohort, conclusion category (plan section 7)
  aauc.csv              item 1: AUC, AAUC, AUC - AAUC; tertiles (primary) and quintiles (robustness); both cohorts
  vs_E1_E5.csv          items 2-3: envelope vs E1 network and vs 0.675; end vs E5 (all 487 only)
  shift.csv             item 4: mean |p(F5) - p(F5x)| for the end conditions; both cohorts
  spearman.csv          item 5: Spearman rho (prediction vs recording length), all and without acidemia; both cohorts
  training_summary.csv  item 6: selected epoch per condition next to E1 and E5

Validation checks (plan section 8; the script stops if any fails): recomputed E1 AUC(F2) = 0.634 and E5 AUC(F5) =
0.749, AUC(F5x) = 0.726 (+-0.0005, all 487); every recording has 15 outer-test predictions per condition and format;
no non-finite values; cohort equal to results/shortcut/cohort.csv. --smoke (pipeline check on
results/shortcut_e6_smoke only) relaxes the completeness checks to the records and folds that were run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.analysis.significance import delong_test
from src.revision.stats_utils import BOOT_ITERS, SEED, auc_pr_ci, holm, paired_delta_ci
from src.shortcut.analyze import aauc_with_ci, averaged, single_auc_test

E1_DIR, E5_DIR = Path("results/shortcut"), Path("results/shortcut_e5")
CONDITIONS = ["env-A1", "end-A1", "env-A2", "end-A2"]
EVALS = {"env-A1": ["F2"], "env-A2": ["F2"], "end-A1": ["F5", "F5x"], "end-A2": ["F5", "F5x"]}
EXPECTED = {("E1", "F2"): 0.634, ("E5", "F5"): 0.749, ("E5", "F5x"): 0.726}
TOL = 0.0005
N_PRED = 15                       # 5 seeds x 3 repeats
LENGTH_ALONE_AUC = 0.675          # plan section 6, item 2 (descriptive)
# Sensitivity cohort (plan section 6, item 7): primary tests (Holm within that cohort) and items 1, 4 and 5 only.

# plan section 7, exact wording
NO_EVIDENCE = "no evidence"
OPPOSITE = "opposite direction"
ENV_SUPPORTED = "can read outcome information from where the recording ends"
ENV_MORE = "reads more than the original network"
END_RELIES = "relies on the end of the recording"
END_FELL = ("the AUC fell when the end was hidden, but this cannot be separated from the effect of an "
            "unfamiliar input")
FAMILY_NONE = ("across three architectures (the original, A1 and A2), we found no evidence that networks trained on "
               "real signal relied on the end of the recording")
FAMILY_ANY = "an order-aware architecture used the shortcut, and the paper's main conclusion changes accordingly"


def fail(msg):
    raise SystemExit(f"VALIDATION FAILED: {msg}")


def cut_points(lengths):
    """As in analyze.py (E4): tertiles and quintiles of all 487 recording lengths, without the outcome."""
    return np.quantile(lengths, [1 / 3, 2 / 3]), np.quantile(lengths, [0.2, 0.4, 0.6, 0.8])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/shortcut_e6")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    d = Path(args.dir)
    out = d / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    # cohort check
    coh = pd.read_csv(d / "cohort.csv", dtype={"record_id": str}, float_precision="round_trip")
    ref = pd.read_csv(E1_DIR / "cohort.csv", dtype={"record_id": str}, float_precision="round_trip")
    if not coh[["record_id", "y", "length_min", "in_primary60"]].equals(ref[["record_id", "y", "length_min", "in_primary60"]]):
        fail("cohort.csv differs from results/shortcut/cohort.csv")
    print("check passed: cohort equals results/shortcut/cohort.csv")
    coh = coh.set_index("record_id")

    # E6 predictions, averaged per condition (averaged() groups by experiment and eval_format only)
    raw6 = pd.read_csv(d / "predictions.csv", dtype={"record_id": str}, float_precision="round_trip")
    if not np.isfinite(raw6.y_proba).all():
        fail("non-finite E6 predicted probabilities")
    conds = [c for c in CONDITIONS if c in set(raw6.condition)]
    if not args.smoke and conds != CONDITIONS:
        fail(f"conditions present {conds}, expected {CONDITIONS}")
    cols = {}
    for c in conds:
        a = averaged(raw6[raw6.condition == c])
        for f in EVALS[c]:
            g = a[a.eval_format == f]
            if not args.smoke:
                if not (g.n_pred == N_PRED).all():
                    fail(f"{c}/{f}: not every recording has {N_PRED} outer-test predictions")
                if set(g.record_id) != set(coh.index):
                    fail(f"{c}/{f}: outer-test records do not cover the cohort")
            cols[f"{c}|{f}"] = g.set_index("record_id").y_proba

    # E1 (F2) and E5 (F5, F5x) predictions, read-only, averaged the same way
    raw1 = pd.read_csv(E1_DIR / "predictions.csv", dtype={"record_id": str}, float_precision="round_trip")
    raw5 = pd.read_csv(E5_DIR / "predictions.csv", dtype={"record_id": str}, float_precision="round_trip")
    a1 = averaged(raw1[raw1.experiment == "E1"])
    a5 = averaged(raw5)
    for (e, f), a in ((("E1", "F2"), a1), (("E5", "F5"), a5), (("E5", "F5x"), a5)):
        g = a[a.eval_format == f]
        if not (g.n_pred == N_PRED).all():
            fail(f"{e}/{f}: not every recording has {N_PRED} outer-test predictions")
        cols[f"{e}|{f}"] = g.set_index("record_id").y_proba
    wide = pd.DataFrame(cols).join(coh[["y", "length_min", "in_primary60"]], how="inner")
    if args.smoke:   # pipeline check only: keep the few recordings that every column covers
        wide = wide.dropna(subset=list(cols))
    if not args.smoke and len(wide) != len(coh):
        fail(f"{len(wide)} recordings after joining, expected {len(coh)}")
    score_cols = list(cols)
    if not np.isfinite(wide[score_cols].to_numpy(float)).all():
        fail("non-finite averaged predictions")

    # recomputed earlier AUCs (all 487 recordings, from the stored predictions)
    full = pd.DataFrame({k: cols[k] for k in ("E1|F2", "E5|F5", "E5|F5x")}).join(coh[["y"]], how="inner")
    for (e, f), expected in EXPECTED.items():
        got = roc_auc_score(full["y"], full[f"{e}|{f}"])
        if abs(got - expected) > TOL:
            fail(f"{e} AUC({f}) = {got:.6f}, expected {expected} +- {TOL}")
        print(f"check passed: {e} AUC({f}) = {got:.6f} (expected {expected} +- {TOL})")

    tert, quint = cut_points(coh["length_min"].to_numpy(float))
    tert_e4, quint_e4 = cut_points(ref["length_min"].to_numpy(float))
    if not (np.array_equal(tert, tert_e4) and np.array_equal(tert, [70.0, 75.0]) and np.array_equal(quint, quint_e4)):
        fail(f"tertile cut-points {tert} differ from E4 (70, 75)")
    print(f"check passed: tertile cut-points {tert.tolist()} (E4); quintiles {quint.tolist()}")

    e6_cols = [k for k in score_cols if k.split("|")[0] in CONDITIONS]
    cohorts = {"all_487": wide, "primary60": wide[wide.in_primary60 == 1]}
    auc_rows, test_rows, aauc_rows, vs_rows, shift_rows, sp_rows = [], [], [], [], [], []
    for cname, w in cohorts.items():
        y = w["y"].to_numpy(int)
        L = w["length_min"].to_numpy(float)
        # AUC table
        for k in e6_cols:
            c, f = k.split("|")
            auc_rows.append({"cohort": cname, "condition": c, "arch": c[-2:], "eval_format": f, "n": len(y),
                             "cases": int(y.sum()), **auc_pr_ci(y, w[k].to_numpy(), BOOT_ITERS, SEED)})
        # item 1: AAUC, tertiles and quintiles
        f5_tert = {}
        for label, cuts in (("tertiles (primary)", tert), ("quintiles (robustness)", quint)):
            strata = np.digitize(L, cuts)
            for k in e6_cols:
                c, f = k.split("|")
                r = aauc_with_ci(y, w[k].to_numpy(), strata, BOOT_ITERS, SEED)
                aauc_rows.append({"cohort": cname, "strata": label, "condition": c, "arch": c[-2:], "eval_format": f, **r})
                if f == "F5" and label.startswith("tertiles"):
                    f5_tert[c] = r
        # item 2 (all 487 only): envelope vs E1 network and vs recording length alone
        env_more = {}
        if cname == "all_487":
            for c in ("env-A1", "env-A2"):
                if f"{c}|F2" not in w:
                    continue
                r = paired_delta_ci(y, w[f"{c}|F2"].to_numpy(), w["E1|F2"].to_numpy(), BOOT_ITERS, SEED)
                env_more[c] = bool(r["delta_ci_low"] > 0)
                vs_rows.append({"item": 2, "arch": c[-2:], "comparison": f"AUC(F2, {c[-2:]}) - AUC(F2, E1 network)",
                                "value": r["delta_auc"], "ci_low": r["delta_ci_low"], "ci_high": r["delta_ci_high"],
                                "note": "E1 network used early stopping on validation PR-AUC (plan section 6, item 2)"})
                auc_c = roc_auc_score(y, w[f"{c}|F2"])
                vs_rows.append({"item": 2, "arch": c[-2:], "comparison": f"AUC(F2, {c[-2:]}) - 0.675 (recording length alone)",
                                "value": auc_c - LENGTH_ALONE_AUC, "ci_low": np.nan, "ci_high": np.nan,
                                "note": "descriptive"})
            # item 3: end vs E5
            for c in ("end-A1", "end-A2"):
                for f in ("F5", "F5x"):
                    if f"{c}|{f}" not in w:
                        continue
                    r = paired_delta_ci(y, w[f"{c}|{f}"].to_numpy(), w[f"E5|{f}"].to_numpy(), BOOT_ITERS, SEED)
                    vs_rows.append({"item": 3, "arch": c[-2:], "comparison": f"AUC({f}, {c[-2:]}) - AUC({f}, E5)",
                                    "value": r["delta_auc"], "ci_low": r["delta_ci_low"], "ci_high": r["delta_ci_high"],
                                    "note": ""})
        # item 4: shift
        for c in ("end-A1", "end-A2"):
            if f"{c}|F5" in w:
                shift_rows.append({"cohort": cname, "condition": c, "arch": c[-2:], "item": "mean |p(F5) - p(F5x)|",
                                   "value": float(np.abs(w[f"{c}|F5"] - w[f"{c}|F5x"]).mean())})
        # item 5: Spearman rho with recording length, all and without acidemia
        for k in e6_cols:
            c, f = k.split("|")
            for subset, m in (("all", np.ones(len(y), bool)), ("without acidemia", y == 0)):
                rho = spearmanr(w[k].to_numpy()[m], L[m]).statistic
                sp_rows.append({"cohort": cname, "condition": c, "arch": c[-2:], "eval_format": f, "subset": subset,
                                "n": int(m.sum()), "spearman_rho": float(rho)})
        # primary tests (section 5), Holm within this cohort (section 5 and item 7)
        tests = []
        for c in CONDITIONS:
            if c.startswith("env") and f"{c}|F2" in w:
                r = single_auc_test(y, w[f"{c}|F2"].to_numpy())
                ci = auc_pr_ci(y, w[f"{c}|F2"].to_numpy(), BOOT_ITERS, SEED)
                tests.append({"condition": c, "arch": c[-2:], "comparison": f"AUC(F2, {c[-2:]}) - 0.5",
                              "test": "two-sided z-test of AUC = 0.5, DeLong variance", "auc": r["auc"],
                              "estimate": r["auc"] - 0.5, "ci_low": ci["roc_auc_ci_low"] - 0.5,
                              "ci_high": ci["roc_auc_ci_high"] - 0.5, "p_value": r["p_value"]})
            elif c.startswith("end") and f"{c}|F5" in w:
                dl = delong_test(y, w[f"{c}|F5"].to_numpy(), w[f"{c}|F5x"].to_numpy())
                ci = paired_delta_ci(y, w[f"{c}|F5"].to_numpy(), w[f"{c}|F5x"].to_numpy(), BOOT_ITERS, SEED)
                tests.append({"condition": c, "arch": c[-2:], "comparison": f"AUC(F5, {c[-2:]}) - AUC(F5x, {c[-2:]})",
                              "test": "paired two-sided DeLong", "auc": np.nan, "estimate": dl["auc_diff"],
                              "ci_low": ci["delta_ci_low"], "ci_high": ci["delta_ci_high"], "p_value": dl["p_value"]})
        hp = holm([t["p_value"] for t in tests]) if tests else []
        relies_any = False
        for t, h in zip(tests, hp):
            supported = bool(h < 0.05 and t["estimate"] > 0)
            opposite = bool(h < 0.05 and t["estimate"] < 0)
            c = t["condition"]
            row = {"cohort": cname, "n": len(y), "cases": int(y.sum()), **t, "holm_p": h, "holm_family_size": len(tests),
                   "supported": supported, "opposite_direction": opposite}
            if c.startswith("env"):
                more = env_more.get(c)          # judged only from item 2 (all 487 only)
                row["more_than_original"] = more if more is not None else np.nan
                row["f5_auc_minus_aauc_tertiles"] = row["f5_aauc_ci_low"] = row["f5_aauc_ci_high"] = np.nan
                row["f5_aauc_ci_above_0"] = np.nan
                if supported:
                    concl = ENV_SUPPORTED + (f"; {ENV_MORE}" if more else "")
                else:
                    concl = NO_EVIDENCE + (f" ({OPPOSITE})" if opposite else "")
            else:
                r = f5_tert[c]
                above0 = bool(r["diff_ci_low"] > 0)
                row.update({"more_than_original": np.nan, "f5_auc_minus_aauc_tertiles": r["auc_minus_aauc"],
                            "f5_aauc_ci_low": r["diff_ci_low"], "f5_aauc_ci_high": r["diff_ci_high"],
                            "f5_aauc_ci_above_0": above0})
                if supported and above0:
                    concl = END_RELIES
                    relies_any = True
                elif supported:
                    concl = END_FELL
                else:
                    concl = NO_EVIDENCE + (f" ({OPPOSITE})" if opposite else "")
            row["conclusion"] = concl
            test_rows.append(row)
        n_end = sum(1 for t in tests if t["condition"].startswith("end"))
        for row in test_rows:
            if row["cohort"] == cname:
                row["end_family_conclusion"] = (FAMILY_ANY if relies_any else FAMILY_NONE) if n_end == 2 else np.nan

    # item 6: training summary, next to E1 and E5
    log6 = pd.read_csv(d / "training_log.csv")
    log1 = pd.read_csv(E1_DIR / "training_log.csv")
    log1 = log1[log1.experiment == "E1"]
    log5 = pd.read_csv(E5_DIR / "training_log.csv")
    if not args.smoke and len(log6) != 300:
        fail(f"E6 training log has {len(log6)} fits, expected 300")
    if not np.isfinite(log6.best_val_loss.astype(float)).all():
        fail("non-finite best validation loss in the E6 training log")
    tr_rows = []
    groups = [(c, "lowest validation loss", log6[log6.condition == c]) for c in CONDITIONS if c in set(log6.condition)]
    groups += [("E1 (original network, F2)", "highest validation PR-AUC", log1),
               ("E5 (original network, F5)", "lowest validation loss", log5)]
    for name, crit, g in groups:
        tr_rows.append({"condition": name, "early_stopping": crit, "n_fits": len(g),
                        "best_epoch_median": float(g.best_epoch.median()), "best_epoch_min": int(g.best_epoch.min()),
                        "best_epoch_max": int(g.best_epoch.max()), "n_fits_best_epoch_1": int((g.best_epoch == 1).sum())})

    pd.DataFrame(auc_rows).to_csv(out / "auc.csv", index=False)
    pd.DataFrame(test_rows).to_csv(out / "primary_tests.csv", index=False)
    pd.DataFrame(aauc_rows).to_csv(out / "aauc.csv", index=False)
    pd.DataFrame(vs_rows).to_csv(out / "vs_E1_E5.csv", index=False)
    pd.DataFrame(shift_rows).to_csv(out / "shift.csv", index=False)
    pd.DataFrame(sp_rows).to_csv(out / "spearman.csv", index=False)
    pd.DataFrame(tr_rows).to_csv(out / "training_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
        print(pd.DataFrame(test_rows)[["cohort", "condition", "estimate", "ci_low", "ci_high", "p_value", "holm_p",
                                       "conclusion"]].to_string())
    print(f"all validation checks passed; wrote {out}")


if __name__ == "__main__":
    main()
