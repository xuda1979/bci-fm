"""PD medication ON/OFF state classification on ds003490 (Cavanagh, CC0).

ds003490 PD subjects each have two rest sessions: ses-01 = medication ON,
ses-02 = medication OFF.  This is a within-subject clinical-state task that
does NOT need cross-subject generalization to be usable: whether CBraMod
features can tell ON from OFF within a patient's own recordings.

Protocols (both on the SAME frozen CBraMod features used everywhere else):
  A. within-subject: per-PD-subject 5-fold window CV -> macro bal_acc averaged
     over subjects (11 PD, ses-01 ON vs ses-02 OFF windows).
  B. cross-subject LOSO: train MLP on 10 PD subjects, test on the held-out
     subject, per-window bal_acc -> does the ON/OFF marker generalize?

Usage:
  python3 src/probe_med.py --suffix '*_parkinson490.npz' --tag parkinson_med
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from braindecode.models import CBraMod
from safetensors.torch import load_file

WEIGHTS = "models/model.safetensors"
RESULTS_DIR = "results"
CACHE = "data/processed_unified/_featcache"


def device():
    if torch.backends.mps.is_available():
        return "mps"
    try:
        import torch_npu  # noqa
        if torch.npu.is_available():
            return "npu"
    except Exception:
        pass
    return "cpu"


def pool(feats):
    f = feats.float()
    return torch.cat([f.mean(dim=(1, 2)), f.std(dim=(1, 2)), f.amax(dim=(1, 2))],
                     dim=-1)


def extract(X, backbone, dev, bs=8, tag=""):
    n = len(X)
    out = []
    backbone.eval()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, bs):
            xb = torch.from_numpy(np.asarray(X[i:i + bs]).astype(np.float32))
            xb = xb.npu() if dev == "npu" else xb.to(dev)
            feats = backbone(xb, return_features=True)["features"].cpu()
            out.append(pool(feats).numpy().astype(np.float32))
            if (i // bs) % 100 == 0:
                print(f"      {tag} {i}/{n} ({time.time()-t0:.0f}s)", flush=True)
    return np.concatenate(out)


def load_pd(processed_dir, suffix, backbone, dev, bs=8):
    """Return list of dicts {sub, feats(ON/F), feats(OFF/F), ...} for PD subj."""
    files = sorted(glob.glob(os.path.join(processed_dir, suffix)))
    subj = []
    for f in files:
        base = f[:-4]
        if not os.path.exists(base + ".y_med.npy"):
            d = np.load(f, allow_pickle=True)
            if not os.path.exists(base + ".X.npy"):
                np.save(base + ".X.npy", d["X"].astype(np.float16))
                np.save(base + ".y.npy", d["y"].astype(np.int64))
                json.dump(json.loads(str(d["meta"])), open(base + ".json", "w"))
            if "y_med" in d:
                np.save(base + ".y_med.npy",
                        d["y_med"].astype(np.int64))
        X = np.load(base + ".X.npy", mmap_mode="r")
        meta = json.load(open(base + ".json"))
        if meta.get("group") != "PD":
            continue
        y = np.load(base + ".y.npy")
        y_med = np.load(base + ".y_med.npy") if os.path.exists(
            base + ".y_med.npy") else np.full(len(y), -1, dtype=np.int64)
        idx = np.where(y_med >= 0)[0]
        if len(idx) < 4:
            print(f"   {meta['subject']}: skip (<4 med-labeled windows)",
                  flush=True)
            continue
        sel_on = (y_med == 1)
        sel_off = (y_med == 0)
        cache = os.path.join(CACHE, os.path.basename(base) + ".npy")
        if os.path.exists(cache):
            F = np.load(cache)
        else:
            print(f"   extracting {meta['subject']} ({len(X)} win)", flush=True)
            F = extract(X, backbone, dev, bs, tag=meta["subject"])
            np.save(cache, F)
        subj.append({
            "sub": meta["subject"], "F_on": F[sel_on], "F_off": F[sel_off],
            "n_on": int(sel_on.sum()), "n_off": int(sel_off.sum()),
        })
        print(f"   {meta['subject']}: ON {int(sel_on.sum())} / OFF "
              f"{int(sel_off.sum())}", flush=True)
    return subj


def within_subject(subj, folds=5, seed=42):
    from sklearn.neural_network import MLPClassifier
    accs, baccs, per = [], [], []
    rng = np.random.RandomState(seed)
    for s in subj:
        F = np.concatenate([s["F_on"], s["F_off"]])
        yy = np.concatenate([np.ones(len(s["F_on"]), np.int64),
                             np.zeros(len(s["F_off"]), np.int64)])
        n = len(yy)
        if n < 10:
            continue
        yv = rng.permutation(n)
        fa = []
        for k in range(folds):
            te = yv[k::folds]
            tr = np.setdiff1d(yv, te)
            Xtr, Xte = F[tr], F[te]
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                                early_stopping=True, random_state=42)
            clf.fit((Xtr - mu) / sd, yy[tr])
            pr = clf.predict((Xte - mu) / sd)
            rec = [float((pr[yy[te] == c] == c).mean())
                   for c in (0, 1) if (yy[te] == c).sum() > 0]
            fa.append(float(np.mean(rec)))
        accs.append(float((np.mean(fa))))
        baccs.append(float(np.mean(fa)))
        print(f"  within-subject {s['sub']}: bal={np.mean(fa):.3f} "
              f"ON={s['n_on']} OFF={s['n_off']}", flush=True)
        per.append({"sub": s["sub"], "bal": float(np.mean(fa)),
                    "n_on": s["n_on"], "n_off": s["n_off"]})
    return per, (np.mean(baccs) if baccs else 0.0), \
        (np.std(baccs) if baccs else 0.0)


def cross_subject(subj):
    from sklearn.neural_network import MLPClassifier
    rows = []
    for i, s in enumerate(subj):
        rest = [j for j in range(len(subj)) if j != i]
        Xtr = np.concatenate([np.concatenate([subj[j]["F_on"], subj[j]["F_off"]])
                              for j in rest])
        ytr = np.concatenate([np.concatenate([np.ones(len(subj[j]["F_on"]), np.int64),
                                              np.zeros(len(subj[j]["F_off"]), np.int64)])
                              for j in rest])
        Xte = np.concatenate([s["F_on"], s["F_off"]])
        yte = np.concatenate([np.ones(len(s["F_on"]), np.int64),
                              np.zeros(len(s["F_off"]), np.int64)])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                            early_stopping=True, random_state=42)
        clf.fit((Xtr - mu) / sd, ytr)
        pr = clf.predict((Xte - mu) / sd)
        rec = [float((pr[yte == c] == c).mean())
               for c in (0, 1) if (yte == c).sum() > 0]
        bal = float(np.mean(rec))
        rows.append({"sub": s["sub"], "bal": bal,
                     "n_on": s["n_on"], "n_off": s["n_off"]})
        print(f"  LOSO {s['sub']}: bal={bal:.3f} ON={s['n_on']} OFF={s['n_off']}",
              flush=True)
    return rows, float(np.mean([r["bal"] for r in rows])), \
        float(np.std([r["bal"] for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--suffix", default="*_parkinson490.npz")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tag", default="parkinson_med")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    dev = device()
    print(f"device={dev}", flush=True)
    backbone = CBraMod(n_chans=19, n_outputs=2, n_times=6000).to(dev)
    backbone.load_state_dict(load_file(WEIGHTS), strict=False)
    print(f"weights={WEIGHTS}", flush=True)

    subj = load_pd(args.processed_dir, args.suffix, backbone, dev, args.bs)
    print(f"PD subjects with ON/OFF: {len(subj)}", flush=True)
    if not subj:
        raise SystemExit("no PD subjects with med-labeled windows")

    wrows, wmean, wstd = within_subject(subj, args.folds)
    crows, cmean, cstd = cross_subject(subj)
    out = {"task": "pd_medication_onoff", "probe": "mlp",
           "device": dev, "n_subjects": len(subj),
           "within_subject": {"protocol": "per-subject 5-fold window CV",
                              "mean_bal": wmean, "std_bal": wstd, "rows": wrows},
           "cross_subject_loso": {"protocol": "LOSO across PD subjects",
                                  "mean_bal": cmean, "std_bal": cstd, "rows": crows}}
    path = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\npd_med on/off within-subject: {wmean:.3f} +/- {wstd:.3f} "
          f"(chance 0.500) -> {path}", flush=True)
    print(f"pd_med on/off cross-subject LOSO: {cmean:.3f} +/- {cstd:.3f} -> {path}",
          flush=True)


if __name__ == "__main__":
    main()
