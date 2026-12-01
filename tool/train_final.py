"""Final ELNN M for the shear tool: trained on all 547 shear-failure deep beams, phi05 from out-of-bag beams.

    python TOOL/train_final.py

Same training as Experiments/Phase4/run_variants.py (ELNN branch, variant M): 30 bagged learners, each on its
own bootstrap of the pooled beams and 12 of the 18 inputs, monotonic penalty on a/d, fc and rho_w (Chapter 3
grid), lambda = 10, sigma = std of the targets, early stopping on the learner's out-of-bag beams.
Settings fixed by TOOL/DESIGN.md: 3 x 100 hidden units (chosen in 7 of 20 thesis splits), alpha = 0.001
(median alpha of those 7), seed 191000. A beam's OOB prediction is the 1/OOB-RMSE weighted mean of the
surviving learners that never saw it; phi05 = 27th smallest V_exp / V_oob (k = floor(548 * 0.05)).
Writes final_model.npz, final_preprocessor.json, final_oob.csv, final_full_pred.csv, final_summary.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CE199_MONO"] = "ad,fc,rho"   # must precede the run_variants import
os.environ["CE199_GRID"] = "ch3"

TOOL = Path(__file__).resolve().parent
ROOT = TOOL.parent
for p in (ROOT / "Experiments" / "Phase4", ROOT / "Experiments" / "Pak_Reproduction" / "baselines",
          ROOT / "Experiments" / "Pak_Reproduction" / "preprocessing" / "etc"):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_variants as RV  # noqa: E402
import physics as PH  # noqa: E402
from ce199_preprocessing import FittedPreprocessor, fit_preprocessor  # noqa: E402
from phase4_train import PhysNet, fit  # noqa: E402

SEED, ALPHA, LAM, UNITS, LAYERS = 191000, 0.001, 10.0, 100, 3
DATA = ROOT / "Data" / "pak_target_shear_only.csv"
NPZ, PRE = TOOL / "final_model.npz", TOOL / "final_preprocessor.json"


def load_data():
    """-> standardized X (547 x 18), y (kN), ids, preprocessor (fitted on all 547, target unscaled)."""
    frame = pd.read_csv(DATA)
    if PRE.exists():
        pre = FittedPreprocessor.load_json(PRE)
    else:
        pre = fit_preprocessor(frame, SEED, "final_all547", scale_target=False)
        pre.save_json(PRE)
    t = pre.transform(frame)
    return t["X"], t["y"], t["ids"], pre


def load_final():
    """-> predict(X_std) in kN: weighted mean of the surviving learners (linear output, variant M)."""
    W = np.load(NPZ)
    learners = []
    for b in range(RV.NUM_LEARNERS):
        if not bool(W[f"survives{b:02d}"]):
            continue
        n = sum(k.startswith(f"learner{b:02d}_W") for k in W.files)
        net = PhysNet([W[f"learner{b:02d}_W{i}"] for i in range(n)], [W[f"learner{b:02d}_b{i}"] for i in range(n)], "none")
        learners.append((net, W[f"feat{b:02d}"], float(W[f"weight{b:02d}"])))
    wsum = sum(w for _, _, w in learners)
    return lambda X: sum(w * net.raw(np.asarray(X)[:, f]) for net, f, w in learners) / wsum


def train_final() -> dict:
    t0 = time.time()
    X, y, ids, pre = load_data()
    lo, hi = PH.bounds_for(ids, RV.BND)
    sigma = float(np.std(y))
    maker = RV.makers_for(X, ids, pre)
    spec = RV.make_spec("M", lam=LAM)
    arrays, oob_sets, preds_oob = {}, [], []
    for b in range(RV.NUM_LEARNERS):
        feat = RV.subspace_indices(X.shape[1], SEED, b)
        boot, oob = RV.bootstrap_indices(len(X), SEED, b)
        r = fit(X[boot][:, feat], y[boot], X[oob][:, feat], y[oob], [len(feat)] + [UNITS] * LAYERS + [1], ALPHA,
                SEED * 1000 + b, bound=spec["bound"], project=spec["project"], lam_b=spec["lam_b"], lam=spec["lam"],
                sigma=sigma, lo=lo[boot], hi=hi[boot], lov=lo[oob], hiv=hi[oob],
                anchors=RV.anchors_from(maker, boot, feat=feat))
        p_oob = r.model.raw(X[oob][:, feat])
        oob_r2 = 1 - np.sum((y[oob] - p_oob) ** 2) / np.sum((y[oob] - y[oob].mean()) ** 2)
        rmse = float(np.sqrt(np.mean((y[oob] - p_oob) ** 2)))
        for i, (Wi, bi) in enumerate(zip(r.model.coefs_, r.model.intercepts_)):
            arrays[f"learner{b:02d}_W{i}"], arrays[f"learner{b:02d}_b{i}"] = Wi, bi
        arrays[f"feat{b:02d}"], arrays[f"weight{b:02d}"] = feat, 1.0 / rmse
        arrays[f"survives{b:02d}"] = oob_r2 > 0.0
        oob_sets.append(oob)
        preds_oob.append(p_oob)
        print(f"learner {b:02d}: epochs {r.best_epoch}, OOB R2 {oob_r2:.3f}, RMSE {rmse:.1f} kN, "
              f"{time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(NPZ, **arrays)

    num, den, cnt = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X), int)
    for b, (oob, p) in enumerate(zip(oob_sets, preds_oob)):
        if arrays[f"survives{b:02d}"]:
            w = arrays[f"weight{b:02d}"]
            num[oob] += w * p
            den[oob] += w
            cnt[oob] += 1
    has = cnt > 0
    v_oob = np.where(has, num / np.where(has, den, 1), np.nan)
    pd.DataFrame({"specimen_id": ids, "observed_Vu_kN": y, "oob_pred_kN": v_oob, "n_oob_learners": cnt}
                 ).to_csv(TOOL / "final_oob.csv", index=False)
    full = load_final()(X)
    pd.DataFrame({"specimen_id": ids, "observed_Vu_kN": y, "pred_kN": full}).to_csv(TOOL / "final_full_pred.csv", index=False)

    yo, po = y[has], v_oob[has]
    n = len(yo)
    k = math.floor((n + 1) * 0.05)
    phi05 = float(np.sort(yo / po)[k - 1])
    out = {"phi05": phi05, "k": k, "n_oob_beams": int(n), "oob_r2": float(1 - np.sum((yo - po) ** 2) / np.sum((yo - yo.mean()) ** 2)),
           "oob_rmse": float(np.sqrt(np.mean((yo - po) ** 2))),
           "n_survivors": int(sum(bool(arrays[f"survives{b:02d}"]) for b in range(RV.NUM_LEARNERS))),
           "unsafe_pct_at_phi05": float(100 * np.mean(yo < phi05 * po)), "mean_ratio_design": float(np.mean(yo / (phi05 * po))),
           "settings": {"seed": SEED, "alpha": ALPHA, "lam": LAM, "units": UNITS, "layers": LAYERS, "sigma": sigma},
           "runtime_min": (time.time() - t0) / 60}
    (TOOL / "final_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    train_final()
