"""E7 adapter: CTG-RP-PC (Coimbra et al. 2025, SBCAS; github.com/andrecoimbra/CTG-RP-PC, MIT licence).
Plan: results/e7/PREREGISTRATION_E7.md; definitions: results/e7/ADAPTERS.md.

Run with the pipeline's own environment (results/e7/third_party/CTG-RP-PC/.venv), from the repository root:

    results/e7/third_party/CTG-RP-PC/.venv/Scripts/python.exe -m src.e7.ctg_rp_pc_adapter [--smoke]

Reproduces the notebook CTG_Train_Models.ipynb, section "Generate Recurrence Plots and Datasets" and "CNN - RP"
(the paper's main configuration): balance_files (random.seed(123)) -> recurrence plots of the last valid 15 min
(policy 'late_valid', d=2, tau=1, percentages 1/3/10, cmap 'binary', n_dec=4) -> labels (random.seed(1234),
pH threshold 7.15) -> 10-fold KFold over recordings (random_state=42) -> ModelArticle, fine_tune(10), 64x64, bs=64.
The notebook's own cells (imports, ModelArticle, get_dataloaders) are executed from the cloned notebook file, so no
third-party code is copied into this repository. Allowed modifications only (plan section 4):
  * data paths: the notebook's /content paths are replaced by a COPY of data/raw/ctu-uhb-ctgdb in
    results/e7/runs/ctg_rp_pc/ (balance_files deletes files from the directory it is given);
  * fixed random seeds: fastai set_seed(42 + fold, reproducible=True) before each fold (the notebook sets none);
  * saving per-image predictions and record identifiers.
End-related test (plan section 5, item 4(b), window anchored to delivery): the same fitted models predict recurrence
plots made by the same function and parameters from the first valid 15 min (policy 'early_valid').
Outcome coding: the notebook's label is 1 for pH >= 7.15 (normal) and 0 for pH < 7.15; the acidemia score saved here
is the model's probability of label 0.
Writes results/e7/runs/ctg_rp_pc/predictions_ctg_rp_pc.csv (record_id, fname, fold, y, p_late, p_early) and
run_info.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TP = ROOT / "results/e7/third_party/CTG-RP-PC"
RUN = ROOT / "results/e7/runs/ctg_rp_pc"
DATA = ROOT / "data/raw/ctu-uhb-ctgdb"
NB = TP / "CTG_Train_Models.ipynb"
THRESHOLD_PH = 7.15


def cell(nb, k):
    return "".join(nb["cells"][k]["source"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="eligibility smoke run: first fold only")
    args = ap.parse_args()
    t0 = time.time()
    RUN.mkdir(parents=True, exist_ok=True)
    data = RUN / ("ctu-uhb-ctgdb_smoke" if args.smoke else "ctu-uhb-ctgdb")
    img_late = RUN / ("images_rp_late_valid_15min" + ("_smoke" if args.smoke else ""))
    img_early = RUN / ("images_rp_early_valid_15min" + ("_smoke" if args.smoke else ""))
    for p in (data, img_late, img_early):
        if p.exists():
            shutil.rmtree(p)
    shutil.copytree(DATA, data)                     # balance_files deletes files: never on data/raw
    sys.path.insert(0, str(TP / "src"))
    nb = json.load(open(NB, encoding="utf-8"))
    assert cell(nb, 23).find("POLICY='late_valid'") >= 0 and "SEG_LENGTH = 15" in cell(nb, 23)
    assert "fine_tune(10)" in cell(nb, 53) and "ModelArticle()" in cell(nb, 53)
    ns: dict = {}
    exec(cell(nb, 18), ns)                          # notebook imports (fastai.vision.all, src modules)
    exec(cell(nb, 44), ns)                          # ModelArticle and get_dataloaders (Resize(64))
    np, pd, KFold = ns["np"], ns["pd"], ns["KFold"]
    from fastai.torch_core import set_seed

    random.seed(123)
    ns["balance_files"](str(data), threshold=THRESHOLD_PH, verbose=True)
    np.random.seed(1234); random.seed(1234)
    rp_params = ns["gen_recurrence_params"](dimensions=[2], time_delays=[1], percentages=[1, 3, 10],
                                            use_clip_vals=[False])
    for policy, out in (("late_valid", img_late), ("early_valid", img_early)):
        ns["generate_rp_images_segment"](str(data), images_dir=str(out), rp_params=rp_params, policy=policy,
                                         show_signal=False, show_image=False, verbose=False, cmap="binary",
                                         max_seg_min=15, n_dec=4)
    t_img = time.time() - t0
    random.seed(1234)
    recordings, outcomes, results = ns["generate_list"](image_dir=str(img_late), image_file="rp_images_index.json",
                                                        thresh=THRESHOLD_PH, key="pH", verbose=False)
    ns["save_label_file"](results, image_dir=str(img_late), csv_file="labels.csv")

    df = pd.read_csv(img_late / "labels.csv")
    df["prefix"] = df["fname"].apply(lambda x: x.split("_")[0])
    unique_prefixes = df["prefix"].unique()
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    folds = {}
    for fold, (train_idx, test_idx) in enumerate(kf.split(unique_prefixes)):
        folds[fold] = {"train": df[df["prefix"].isin(unique_prefixes[train_idx])],
                       "test": df[df["prefix"].isin(unique_prefixes[test_idx])]}
    ns["folds"] = folds
    rows, fold_secs = [], []
    for fold in range(1 if args.smoke else len(folds)):
        tf = time.time()
        set_seed(42 + fold, reproducible=True)
        dls = ns["get_dataloaders"](fold, str(img_late), 64)
        learn = ns["Learner"](dls, ns["ModelArticle"](), loss_func=ns["CrossEntropyLossFlat"](),
                              metrics=[ns["accuracy"]])
        with learn.no_bar(), learn.no_logging():
            learn.fine_tune(10)
        test_df = folds[fold]["test"]
        k0 = list(dls.vocab).index(0)               # label 0 = pH < 7.15 (acidemia)
        pl, _ = learn.get_preds(dl=dls.test_dl(test_df["fname"].apply(lambda x: Path(img_late) / x)))
        pe, _ = learn.get_preds(dl=dls.test_dl(test_df["fname"].apply(lambda x: Path(img_early) / x)))
        for (fname, lab, pre), a, b in zip(test_df[["fname", "label", "prefix"]].itertuples(index=False),
                                           pl[:, k0].numpy(), pe[:, k0].numpy()):
            rows.append({"record_id": pre, "fname": fname, "fold": fold, "y": int(int(lab) == 0),
                         "p_late": float(a), "p_early": float(b)})
        fold_secs.append(round(time.time() - tf, 1))
        print(f"[fold {fold}] {fold_secs[-1]} s", flush=True)
    pred = pd.DataFrame(rows)
    hea = {p.stem: p for p in DATA.glob("*.hea")}
    import wfdb
    pred["length_min"] = pred.record_id.map(lambda r: wfdb.rdheader(str(DATA / r)).sig_len / 4 / 60)
    pred.to_csv(RUN / ("predictions_ctg_rp_pc" + ("_smoke" if args.smoke else "") + ".csv"), index=False)
    import torch
    info = {"smoke": args.smoke, "n_recordings_balanced": int(df.prefix.nunique()), "n_images": int(len(df)),
            "image_seconds": round(t_img, 1), "fold_seconds": fold_secs, "total_seconds": round(time.time() - t0, 1),
            "torch": torch.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "commit_third_party": subprocess.run(["git", "-C", str(TP), "rev-parse", "HEAD"], capture_output=True,
                                                 text=True).stdout.strip(),
            "listdir_order_note": "balance_files shuffles os.listdir() order; on Windows this order is alphabetical, "
                                  "on the authors' Colab (Linux) it was not specified"}
    json.dump(info, open(RUN / ("run_info" + ("_smoke" if args.smoke else "") + ".json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
