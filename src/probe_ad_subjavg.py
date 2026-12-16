"""Reproduce the paper's "冻结特征 + 平衡 LR（被试平均）" ds004504 dementia probe.

The paper §(E) table cites a subject-averaged balanced-LR probe of 0.516
(per-class recalls control 0.75 / AD 0.59 / FTD 0.21), computed in commit
70a2a0d but never saved as a JSON artifact. This script recomputes it so the
load-bearing "0.516 -> 0.590 (finetune gain)" claim is reproducible from source.

Protocol: forward each subject's windows once, POOL per window, then AVERAGE
window features within each subject to one sample per subject (honest "subject
average" — one vote per person, no window-count weighting), train a
class-balanced LogisticRegression under grouped (subject-level) K-fold CV, and
report macro balanced accuracy and per-class recalls.

Reuses the same pooled features but computed fresh (no ad featcache exists).
Mem-heavy (loads CBraMod on MPS): run ONLY when no other accelerator job is live.

Usage:
  python3 src/probe_ad_subjavg.py --folds 5 --tag ad_probe_subjavg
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


def device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pool(feats):
    f = feats.float()
    return torch.cat([f.mean(dim=(1, 2)), f.std(dim=(1, 2)), f.amax(dim=(1, 2))],
                     dim=-1)


def extract(Xmmap, backbone, dev, bs=8, tag=""):
    n = len(Xmmap)
    out = []
    backbone.eval()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, bs):
            xb = torch.from_numpy(np.asarray(Xmmap[i:i + bs]).astype(np.float32))
            xb = xb.to(dev)
            feats = backbone(xb, return_features=True)["features"].cpu()
            out.append(pool(feats).numpy().astype(np.float32))
            if (i // bs) % 100 == 0:
                print(f"      {tag} {i}/{n} ({time.time()-t0:.0f}s)", flush=True)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tag", default="ad_probe_subjavg")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    dev = device()
    print(f"device={dev}", flush=True)

    files = sorted(glob.glob(os.path.join(args.processed_dir, "*_ad.npz")))
    if not files:
        raise SystemExit("no *_ad.npz found")
    backbone = CBraMod(n_chans=19, n_outputs=2, n_times=6000).to(dev)
    backbone.load_state_dict(load_file(WEIGHTS), strict=False)

    # per-subject: extract window features, average to ONE sample per subject
    subs, subj_feat, subj_y = [], [], []
    labels = json.load(open(files[0][:-4] + ".json"))["labels"]
    for f in files:
        d = np.load(f, allow_pickle=True)
        X = d["X"]
        meta = json.load(open(f[:-4] + ".json"))
        print(f"   extracting {meta['subject']} ({meta['group']}, {len(X)} win)",
              flush=True)
        F = extract(X, backbone, dev, args.bs, tag=meta["subject"])
        subj_feat.append(F.mean(axis=0))          # subject-average feature
        subj_y.append(int(d["y"][0]))             # label constant within subject
        subs.append(meta["subject"])

    subj_feat = np.stack(subj_feat)
    subj_y = np.asarray(subj_y)
    n_cls = len(labels)
    uniq = sorted(set(subs))

    from sklearn.linear_model import LogisticRegression
    accs, baccs, recalls = [], [], []
    for fold in range(args.folds):
        test = set(uniq[fold::args.folds])
        tr = [i for i, s in enumerate(subs) if s not in test]
        te = [i for i, s in enumerate(subs) if s in test]
        Xtr, ytr = subj_feat[tr], subj_y[tr]
        Xte, yte = subj_feat[te], subj_y[te]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        acc = float((pred == yte).mean())
        rec = [float((pred[yte == c] == c).mean())
               for c in range(n_cls) if (yte == c).sum() > 0]
        bal = float(np.mean(rec))
        accs.append(acc)
        baccs.append(bal)
        recalls.append({labels[c]: round(r, 3) for c, r in
                        zip([c for c in range(n_cls) if (yte == c).sum() > 0], rec)})
        print(f"  fold{fold}: acc={acc:.3f} bal={bal:.3f} n_te={len(te)} {recalls[-1]}",
              flush=True)

    # pooled per-class recall across all folds (matches paper table columns)
    pooled = {}
    for c in range(n_cls):
        vals = [fr.get(labels[c]) for fr in recalls if labels[c] in fr]
        if vals:
            pooled[labels[c]] = round(float(np.mean(vals)), 3)
    out = {"task": "dementia3", "probe": "lr_subjectavg", "labels": labels,
           "n_subjects": len(uniq), "device": dev, "protocol": "grouped-5-fold",
           "folds": [{"fold": i, "acc": accs[i], "bal_acc": baccs[i],
                      "per_class": recalls[i]} for i in range(args.folds)],
           "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
           "mean_bal_acc": float(np.mean(baccs)),
           "std_bal_acc": float(np.std(baccs)),
           "pooled_per_class_recall": pooled}
    path = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nad subject-avg balanced-LR: bal {np.mean(baccs):.3f} +/- {np.std(baccs):.3f} "
          f"(chance={1/n_cls:.3f}) pooled={pooled} -> {path}", flush=True)


if __name__ == "__main__":
    main()
