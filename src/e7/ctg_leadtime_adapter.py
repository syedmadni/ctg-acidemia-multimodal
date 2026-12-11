"""E7 adapter: ctg-leadtime (Kutlu 2026, github.com/huseyinKutlu/ctg-leadtime, MIT licence).
Plan: results/e7/PREREGISTRATION_E7.md; definitions: results/e7/ADAPTERS.md.

Run with the pipeline's own environment (results/e7/third_party/ctg-leadtime/.venv), from the repository root:

    results/e7/third_party/ctg-leadtime/.venv/Scripts/python.exe -m src.e7.ctg_leadtime_adapter [--smoke]

Steps
 1  Runs the published scripts 02-05 unchanged, as subprocesses, with data and output paths given on their own command
    lines (allowed modification: data paths). Raw data: data/raw/ctu-uhb-ctgdb (PhysioNet CTU-UHB v1.0.0, the same
    files 01_download_ctu_uhb.py retrieves). Outputs: results/e7/runs/ctg_leadtime/ (git-ignored).
 2  Re-fits the paper's headline cell (random forest, physiological feature set SIG_PHYS, window W-15 = the last
    15 min of the recording) with the script's own functions (build_models, make_pipeline), the same folds
    (RepeatedStratifiedKFold 5x3, seed 42) and the same nested RandomizedSearchCV, keeping the fitted model of every
    fold (allowed modification: saving out-of-fold predictions and record identifiers). Its repeat-averaged
    out-of-fold predictions must equal the script's S6_oof_predictions column for W-15|SIG_PHYS when the script's
    selected model is the random forest; otherwise they are compared with the script's T15 AUROC for that cell.
 3  End-related test (plan section 5, item 4(b): window anchored to delivery): the same fitted models predict the
    first 15 min of the same recordings, cleaned with the script's clean_fhr and featurised with its extract().
 Writes results/e7/runs/ctg_leadtime/predictions_ctg_leadtime.csv: record_id, y, length_min, repeat, p_delivery,
 p_start (one row per record and repeat) and run_info.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TP = ROOT / "results/e7/third_party/ctg-leadtime"
RUN = ROOT / "results/e7/runs/ctg_leadtime"
DATA = ROOT / "data/raw/ctu-uhb-ctgdb"
CELL = ("W-15", "SIG_PHYS", "RandomForest")
FS = 4
WIN = 15 * 60 * FS


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, TP / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_scripts(out: Path, fig: Path, smoke: bool):
    py = sys.executable
    steps = [["02_inventory.py", "--data", str(DATA), "--outdir", str(out), "--figdir", str(fig)],
             ["03_build_cohort.py", "--data", str(DATA), "--outdir", str(out), "--figdir", str(fig)],
             ["04_features.py", "--npz", str(out / "cohort_windows.npz"), "--outdir", str(out), "--figdir", str(fig)],
             ["05_model_benchmark.py", "--features", str(out / "features.csv"),
              "--tables", str(out / "T03_cohort_tables.xlsx"), "--dict", str(out / "T04_feature_tables.xlsx"),
              "--outdir", str(out), "--figdir", str(fig)] + (["--screen", "--quick"] if smoke else [])]
    times = {}
    for s in steps:
        t0 = time.time()
        print(f"[run] {' '.join(s[:1])}", flush=True)
        subprocess.run([py, "-X", "utf8", str(TP / s[0]), *s[1:]], check=True, cwd=str(RUN))
        times[s[0]] = round(time.time() - t0, 1)
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="eligibility smoke run: scripts 02-04 in full, 05 with --screen --quick (timing only, not reported)")
    ap.add_argument("--skip-scripts", action="store_true", help="reuse outputs of an earlier complete script run")
    args = ap.parse_args()
    out, fig = RUN / ("smoke_outputs" if args.smoke else "outputs"), RUN / ("smoke_figures" if args.smoke else "figures")
    out.mkdir(parents=True, exist_ok=True); fig.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    times = {} if args.skip_scripts else run_scripts(out, fig, args.smoke)
    if args.smoke:
        json.dump({"smoke": True, "step_seconds": times}, open(RUN / "smoke_info.json", "w"), indent=1)
        print(f"[smoke] step seconds: {times}")
        return

    m03, m04, m05 = load("m03", "03_build_cohort.py"), load("m04", "04_features.py"), load("m05", "05_model_benchmark.py")
    from sklearn.base import clone
    from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold
    from sklearn.metrics import roc_auc_score
    import wfdb

    # --- data exactly as in 05_model_benchmark.main()
    X = pd.read_csv(out / "features.csv"); X["record"] = X["record"].astype(str)
    A = X[X.in_panel_A == 1].copy()
    fd = pd.read_excel(out / "T04_feature_tables.xlsx", sheet_name="T11_feature_dictionary")
    grp = dict(zip(fd["Feature"], fd["Group"]))
    phys = [f for f in fd["Feature"] if grp.get(f) in m05.PHYS_GROUPS and f in A.columns]
    recs = np.sort(A["record"].unique())
    yrec = A.drop_duplicates("record").set_index("record").loc[recs, "event"].to_numpy().astype(int)
    rskf = RepeatedStratifiedKFold(n_splits=m05.N_SPLITS, n_repeats=m05.N_REPEATS, random_state=m05.SEED)
    folds = [(recs[tr], recs[te]) for tr, te in rskf.split(recs, yrec)]
    win, sname, mname = CELL
    W = A[A.window == win].drop_duplicates("record").set_index("record").loc[recs]
    y = W["event"].to_numpy().astype(int)
    Xm = W[phys].to_numpy(dtype=float)
    est, grid, scale = m05.build_models(False)[mname]

    # --- first 15 min of the same recordings, cleaned and featurised by the script's own functions
    rows = []
    for r in recs:
        rec = wfdb.rdrecord(str(DATA / r))
        names = [str(s).upper() for s in rec.sig_name]
        i_fhr = names.index("FHR") if "FHR" in names else 0
        i_uc = names.index("UC") if "UC" in names else (1 if rec.n_sig > 1 else 0)
        sig = np.asarray(rec.p_signal, dtype=float)
        seg_raw, seg_uc = sig[:WIN, i_fhr], sig[:WIN, i_uc]
        cleaned, interp_mask, _ = m03.clean_fhr(seg_raw)
        uc_clean = np.where(np.isfinite(seg_uc) & (seg_uc > 0), seg_uc, np.nan)
        rows.append(m04.extract(cleaned.astype(np.float32).astype(float), uc_clean.astype(np.float32).astype(float),
                                interp_mask.astype(np.uint8), 2.0))
    Fs = pd.DataFrame(rows, index=recs)
    Xs = Fs.reindex(columns=phys).to_numpy(dtype=float)
    lengths = {r: wfdb.rdheader(str(DATA / r)).sig_len / FS / 60 for r in recs}

    # --- re-fit the headline cell, keep every fold's model
    n_iter = 15
    oof_d = np.full((m05.N_REPEATS, len(recs)), np.nan)
    oof_s = np.full((m05.N_REPEATS, len(recs)), np.nan)
    for i, (tr, te) in enumerate(folds):
        rep = i // m05.N_SPLITS
        itr, ite = np.searchsorted(recs, tr), np.searchsorted(recs, te)
        pipe = m05.make_pipeline(clone(est), scale)
        search = RandomizedSearchCV(pipe, grid, n_iter=n_iter, scoring="roc_auc", cv=3, random_state=m05.SEED,
                                    n_jobs=-1, refit=True, error_score=np.nan)
        search.fit(Xm[itr], y[itr])
        best = search.best_estimator_
        oof_d[rep, ite] = best.predict_proba(Xm[ite])[:, 1]
        oof_s[rep, ite] = best.predict_proba(Xs[ite])[:, 1]
        print(f"[fold {i + 1}/{len(folds)}] done", flush=True)

    # --- reproduction check against the script's own output
    perf = pd.read_excel(out / "T05_model_tables.xlsx", sheet_name="T15_performance")
    cell = perf[(perf.Window == win) & (perf["Feature set"] == sname) & (perf.Model == mname)]
    script_auc = float(cell.AUROC.iloc[0])
    ours = round(roc_auc_score(y, np.nanmean(oof_d, axis=0)), 3)
    s6 = pd.read_excel(out / "T05_model_tables.xlsx", sheet_name="S6_oof_predictions")
    col = f"{win}|{sname}"
    same_oof = None
    if col in s6.columns:
        s6p = s6.set_index(s6.record.astype(str)).loc[recs, col].to_numpy(float)
        same_oof = bool(np.allclose(s6p, np.nanmean(oof_d, axis=0), atol=1e-12))
    if ours != script_auc:
        raise SystemExit(f"re-fit AUROC {ours} differs from the script's T15 AUROC {script_auc} for {CELL}")

    pred = pd.concat([pd.DataFrame({"record_id": recs, "y": y, "length_min": [lengths[r] for r in recs],
                                    "repeat": k, "p_delivery": oof_d[k], "p_start": oof_s[k]})
                      for k in range(m05.N_REPEATS)])
    pred.to_csv(RUN / "predictions_ctg_leadtime.csv", index=False)
    info = {"cell": CELL, "n_records": int(len(recs)), "n_events": int(y.sum()), "script_T15_auroc": script_auc,
            "refit_auroc_rounded": ours, "S6_column_identical": same_oof, "first_window_samples": WIN,
            "step_seconds": times, "total_seconds": round(time.time() - t_start, 1),
            "commit_third_party": subprocess.run(["git", "-C", str(TP), "rev-parse", "HEAD"], capture_output=True,
                                                 text=True).stdout.strip()}
    json.dump(info, open(RUN / "run_info.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
