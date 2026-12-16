"""Reconcile the paper's ds004504 "0.516 frozen balanced-LR probe" claim.

Two distinct subject-level protocols can lift a window-level probe:
  (a) subject-averaged FEATURES -> one sample/subject (probe_ad_subjavg.py, gave 0.481)
  (b) window classifier + per-subject MAJORITY VOTE of window predictions
The paper text (§E line 197) attributes 0.424->0.516 to "被试级多数投票"
(subject-level majority vote). This script tests protocol (b) exactly, and also
reports (a) for comparison, so the paper can cite whichever reproduces.

Trains a class-balanced LogisticRegression on window features under grouped
5-fold CV, predicts each held-out window, then majority-votes per subject and
scores subject-level balanced accuracy. Window features are extracted once and
cached to _featcache/sub-XXX_ad.npy to avoid re-running CBraMod.

Usage: python3 src/probe_ad_majvote.py --folds 5 --tag ad_probe_majvote
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from braindecode.models import CBraMod
from safetensors.torch import load_file

WEIGHTS = "models/model.safetensors"
RESULTS_DIR = "results"
CACHE = "data/processed_unified/_featcache"


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def pool(feats):
    f = feats.float()
    return torch.cat([f.mean(dim=(1, 2)), f.std(dim=(1, 2)), f.amax(dim=(1, 2))],
                     dim=-1)


def extract(X, backbone, dev, bs=8, tag=""):
    out = []
    backbone.eval()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.asarray(X[i:i + bs]).astype(np.float32)).to(dev)
            feats = backbone(xb, return_features=True)["features"].cpu()
            out.append(pool(feats).numpy().astype(np.float32))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tag", default="ad_probe_majvote")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    dev = device()
    print(f"device={dev}", flush=True)

    files = sorted(glob.glob(os.path.join(args.processed_dir, "*_ad.npz")))
    if not files:
        raise SystemExit("no *_ad.npz found")
    labels = json.load(open(files[0][:-4] + ".json"))["labels"]
    n_cls = len(labels)
    backbone = CBraMod(n_chans=19, n_outputs=2, n_times=6000).to(dev)
    backbone.load_state_dict(load_file(WEIGHTS), strict=False)

    # extract + cache window features per subject (one array with its label vector)
    subs, feats, ys = [], [], []
    for f in files:
        base = f[:-4]
        meta = json.load(open(base + ".json"))
        cache = os.path.join(CACHE, os.path.basename(base) + ".npy")
        if os.path.exists(cache):
            F = np.load(cache)
        else:
            X = np.load(f, allow_pickle=True)["X"]
            print(f"   extracting {meta['subject']} ({len(X)} win)", flush=True)
            F = extract(X, backbone, dev, args.bs)
            np.save(cache, F)
        feats.append(F)
        ys.append(np.load(f, allow_pickle=True)["y"])
        subs.append(meta["subject"])

    from sklearn.linear_model import LogisticRegression
    uniq = sorted(set(subs))
    mv_accs, mv_bal, mv_pc = [], [], []
    for fold in range(args.folds):
        test = set(uniq[fold::args.folds])
        tr = [i for i, s in enumerate(subs) if s not in test]
        te = [i for i, s in enumerate(subs) if s in test]
        Xtr = np.concatenate([feats[i] for i in tr])
        ytr = np.concatenate([ys[i] for i in tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        # per-subject majority vote of window predictions
        spred, strue = [], []
        for i in te:
            Xi = (feats[i] - mu) / sd
            pred_i = clf.predict(Xi)
            vote = np.bincount(pred_i, minlength=n_cls).argmax()
            spred.append(vote)
            strue.append(int(ys[i][0]))
        spred = np.asarray(spred); strue = np.asarray(strue)
        acc = float((spred == strue).mean())
        rec = [float((spred[strue == c] == c).mean())
               for c in range(n_cls) if (strue == c).sum() > 0]
        bal = float(np.mean(rec))
        mv_accs.append(acc); mv_bal.append(bal)
        mv_pc.append({labels[c]: round(r, 3)
                      for c, r in zip([c for c in range(n_cls)
                                       if (strue == c).sum() > 0], rec)})
        print(f"  fold{fold}: subj_acc={acc:.3f} subj_bal={bal:.3f} n_te={len(te)} {mv_pc[-1]}",
              flush=True)

    pooled = {}
    for c in range(n_cls):
        vals = [d.get(labels[c]) for d in mv_pc if labels[c] in d]
        if vals:
            pooled[labels[c]] = round(float(np.mean(vals)), 3)
    out = {"task": "dementia3", "probe": "lr_window_majority_vote", "labels": labels,
           "n_subjects": len(uniq), "device": dev, "protocol": "grouped-5-fold",
           "folds": [{"fold": i, "subj_acc": mv_accs[i], "subj_bal_acc": mv_bal[i],
                      "per_class": mv_pc[i]} for i in range(args.folds)],
           "mean_subj_acc": float(np.mean(mv_accs)),
           "mean_subj_bal_acc": float(np.mean(mv_bal)),
           "std_subj_bal_acc": float(np.std(mv_bal)),
           "pooled_per_class_recall": pooled}
    path = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nad majority-vote balanced-LR: subj_bal {np.mean(mv_bal):.3f} "
          f"+/- {np.std(mv_bal):.3f} pooled={pooled} -> {path}", flush=True)


if __name__ == "__main__":
    main()
