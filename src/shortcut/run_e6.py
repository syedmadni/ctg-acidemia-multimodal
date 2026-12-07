"""Pre-registered experiment E6 (results/shortcut_e6/PREREGISTRATION_E6.md): training and prediction.
Statistics are computed afterwards by src/shortcut/analyze_e6.py from the files written here.

Two order-aware architectures (src/shortcut/models_e6.py: A1 TransformerPE, A2 BiGRUNet), each in two conditions:
  env-A1, env-A2   train on F2, evaluate on F2
  end-A1, end-A2   train on F5, evaluate on F5 and F5x
2 architectures x 2 conditions x 75 networks = 300 fits. Everything else as in E5 (run_e5.py, imported, not copied):
cohort (asserted equal to results/shortcut/cohort.csv), fixed folds from
results/revision/splits/splits_unfiltered_t60.csv, seed rule, standardisation on the inner training split, training
by run_e5.train_fold_valloss (early stopping on the lowest validation loss), resumable progress files. No tuning,
no occlusion. Run order env-A1, end-A1, env-A2, end-A2, so that a partial run still gives one complete architecture.

    python -m src.shortcut.run_e6                              # full run (resumable)
    python -m src.shortcut.run_e6 --condition env-A1,end-A1    # only the named conditions
    python -m src.shortcut.run_e6 --smoke                      # 1 seed, 2 folds, 2 epochs, small subsets

Outputs (results/shortcut_e6/):
  cohort.csv          record_id, y, length_min, in_primary60
  progress/*.json     one file per (condition, seed, fold): predictions and training info
  predictions.csv     experiment, condition, arch, train_format, eval_format, seed, repeat, fold, role, record_id,
                      y_true, y_proba
  training_log.csv    condition, arch, best_epoch, best_val_loss, val_pr_auc_at_best_epoch, pos_weight per fit
  environment.json    versions, device, git commit, parameter counts
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.shortcut import run_e5
from src.shortcut import run_shortcut
from src.shortcut.models_e6 import ARCHS, n_trainable, parameter_counts
from src.shortcut.run_e5 import check_cohort, train_fold_valloss
from src.shortcut.run_shortcut import SEEDS, build_cohort, predict
from src.utils.seed import set_global_seed

OUT = Path("results/shortcut_e6")
EXPERIMENT = "E6"
EXPECTED_PARAMS = {"A1": 81889, "A2": 90017}   # trainable parameters, checked for every fit
CONDITIONS = {   # in run order
    "env-A1": {"arch": "A1", "train": "F2", "evals": ["F2"]},
    "end-A1": {"arch": "A1", "train": "F5", "evals": ["F5", "F5x"]},
    "env-A2": {"arch": "A2", "train": "F2", "evals": ["F2"]},
    "end-A2": {"arch": "A2", "train": "F5", "evals": ["F5", "F5x"]},
}


def build_format(raw, rids, name):
    """Registered input builders, unchanged: F2 from run_shortcut.py, F5/F5x from run_e5.py."""
    if name == "F2":
        return run_shortcut.build_format(raw, rids, name)
    return run_e5.build_format(raw, rids, name)


@contextmanager
def architecture(arch: str):
    """run_e5.train_fold_valloss builds its network as CTGOnlyModel(input_channels=..., **ENCODER), looked up in the
    run_e5 module at call time. For one fit, that name points to the E6 architecture (same constructor arguments);
    afterwards the registered class is restored. The training function itself is not copied or changed."""
    original = run_e5.CTGOnlyModel
    run_e5.CTGOnlyModel = ARCHS[arch]
    try:
        yield
    finally:
        run_e5.CTGOnlyModel = original


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default=",".join(CONDITIONS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--smoke", action="store_true", help="1 seed, 2 folds, 2 epochs, into results/shortcut_e6_smoke")
    args = ap.parse_args()
    global OUT
    cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text(encoding="utf-8"))
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.smoke:
        OUT = Path("results/shortcut_e6_smoke")
        cfg["training"]["epochs"] = 2
        seeds = seeds[:1]
    conds = [c.strip() for c in args.condition.split(",")]
    unknown = [c for c in conds if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown condition(s): {unknown}; choose from {list(CONDITIONS)}")
    conds = [c for c in CONDITIONS if c in conds]          # always the registered run order
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (OUT / "progress").mkdir(parents=True, exist_ok=True)

    raw, coh, splits = build_cohort()
    check_cohort(coh)
    if args.smoke:
        splits = splits[:2]
    rid = coh["record_id"].to_numpy()
    y = coh["y"].to_numpy(int)
    coh[["record_id", "y", "length_min", "in_primary60"]].to_csv(OUT / "cohort.csv", index=False)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = "unknown"
    (OUT / "environment.json").write_text(json.dumps({
        "python": platform.python_version(), "torch": torch.__version__, "device": str(device),
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": commit, "n": int(len(y)), "cases": int(y.sum()), "seeds": seeds, "conditions": conds,
        "parameter_counts": parameter_counts(), "smoke": bool(args.smoke)}, indent=1), encoding="utf-8")
    print(f"cohort n={len(y)} cases={int(y.sum())} device={device} commit={commit} conditions={conds}", flush=True)

    cache = {}
    def fmt(name):
        if name not in cache:
            cache[name] = build_format(raw, rid, name)
        return cache[name]

    for cond in conds:
        spec = CONDITIONS[cond]
        Xtrain = fmt(spec["train"])
        for seed in seeds:
            for sp in splits:
                tag = f"{EXPERIMENT}_{cond}_seed{seed}_{sp['fold_name']}"
                pf = OUT / "progress" / f"{tag}.json"
                if pf.exists():
                    continue
                t0 = time.time()
                set_global_seed(seed + int(sp["repeat"]) * 100 + int(sp["fold"]))
                tr, va, te = (np.asarray(sp[k], dtype=int) for k in ("inner_train_idx", "val_idx", "outer_test_idx"))
                if args.smoke:  # pipeline check only: small subsets (as in run_shortcut.py / run_e5.py)
                    tr, va, te = tr[:64], np.concatenate([va[y[va] == 1][:4], va[y[va] == 0][:28]]), te[:24]
                mu = Xtrain[tr].reshape(-1, Xtrain.shape[-1]).mean(axis=0)
                sd = Xtrain[tr].reshape(-1, Xtrain.shape[-1]).std(axis=0)
                sd = np.where(sd < 1e-6, 1.0, sd)
                norm = lambda A: ((A - mu) / sd).astype(np.float32)
                Xn = norm(Xtrain)
                with architecture(spec["arch"]):
                    model, info = train_fold_valloss(Xn[tr], y[tr], Xn[va], y[va], cfg, seed, device)
                if not isinstance(model, ARCHS[spec["arch"]]):
                    raise RuntimeError(f"{tag}: trained {type(model).__name__}, expected {ARCHS[spec['arch']].__name__}")
                assert n_trainable(model) == EXPECTED_PARAMS[spec["arch"]], \
                    f"{tag}: {n_trainable(model)} trainable parameters, expected {EXPECTED_PARAMS[spec['arch']]}"
                rows = []
                for name in spec["evals"]:
                    Xe = norm(fmt(name))
                    for role, idx in (("outer_test", te), ("val", va)):
                        p = 1 / (1 + np.exp(-predict(model, Xe[idx], device)))
                        rows += [{"experiment": EXPERIMENT, "condition": cond, "arch": spec["arch"],
                                  "train_format": spec["train"], "eval_format": name, "seed": seed,
                                  "repeat": int(sp["repeat"]), "fold": int(sp["fold"]), "role": role,
                                  "record_id": rid[i], "y_true": int(y[i]), "y_proba": float(v)}
                                 for i, v in zip(idx, p)]
                pf.write_text(json.dumps({"rows": rows,
                                          "info": {**info, "experiment": EXPERIMENT, "condition": cond,
                                                   "arch": spec["arch"], "seed": seed, "fold_name": sp["fold_name"],
                                                   "seconds": round(time.time() - t0, 1)}}), encoding="utf-8")
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"[done] {tag} {time.time() - t0:.0f}s best_epoch={info['best_epoch']} "
                      f"val_loss={info['best_val_loss']:.4f}", flush=True)

    preds, logs = [], []
    for pf in sorted((OUT / "progress").glob("*.json")):
        d = json.loads(pf.read_text(encoding="utf-8"))
        preds += d["rows"]
        logs.append(d["info"])
    pd.DataFrame(preds).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(logs).to_csv(OUT / "training_log.csv", index=False)
    print(f"wrote {OUT}/predictions.csv ({len(preds)} rows)", flush=True)


if __name__ == "__main__":
    main()
