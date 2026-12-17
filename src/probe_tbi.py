"""Frozen CBraMod feature extraction + probe for OpenNeuro ds005114 mild TBI
diagnosis (binary: mTBI / Control, DPX task, sub-acute patients).

Same foundation-model probe protocol as probe_sz.py: forward ONCE, pool
[B,19,P,D] -> [B,3D], cache, train a cheap classifier under grouped
(subject-level) K-fold CV.  All windows from a subject share the same diagnosis
label, so folds MUST split by subject to avoid leakage.

Usage:
  python3 src/probe_tbi.py --processed-dir data/processed_unified --folds 5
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


def extract(Xmmap, backbone, dev, bs=8, tag=""):
    n = len(Xmmap)
    out = []
    backbone.eval()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, bs):
            xb = torch.from_numpy(np.asarray(Xmmap[i:i + bs]).astype(np.float32))
            xb = xb.npu() if dev == "npu" else xb.to(dev)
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
    ap.add_argument("--tag", default="tbi_probe")
    ap.add_argument("--clf", default="mlp", choices=["lr", "mlp"])
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    dev = device()
    print(f"device={dev}", flush=True)

    files = sorted(glob.glob(os.path.join(args.processed_dir, "*_tbi.npz")))
    if not files:
        raise SystemExit("no *_tbi.npz found")
    backbone = CBraMod(n_chans=19, n_outputs=2, n_times=6000).to(dev)
    backbone.load_state_dict(load_file(WEIGHTS), strict=False)

    for f in files:
        base = f[:-4]
        if not os.path.exists(base + ".X.npy"):
            d = np.load(f, allow_pickle=True)
            np.save(base + ".X.npy", d["X"].astype(np.float16))
            np.save(base + ".y.npy", d["y"].astype(np.int64))

    subs, feats, ys = [], [], []
    for f in files:
        base = f[:-4]
        X = np.load(base + ".X.npy", mmap_mode="r")
        y = np.load(base + ".y.npy")
        meta = json.load(open(base + ".json"))
        cache = os.path.join(CACHE, os.path.basename(base) + ".npy")
        if os.path.exists(cache):
            F = np.load(cache)
        else:
            print(f"   extracting {meta['subject']} ({meta['group']}, {len(X)} win)",
                  flush=True)
            F = extract(X, backbone, dev, args.bs, tag=meta["subject"])
            np.save(cache, F)
        feats.append(F)
        ys.append(y)
        subs.append(meta["subject"])
        print(f"   {meta['subject']} ({meta['group']}): feat {F.shape}", flush=True)

    labels = json.load(open(files[0][:-4] + ".json"))["labels"]
    n_cls = len(labels)
    uniq = sorted(set(subs))
    accs = []
    baccs = []
    rows = []
    from sklearn.neural_network import MLPClassifier
    from sklearn.linear_model import LogisticRegression
    for fold in range(args.folds):
        test = set(uniq[fold::args.folds])
        tr = [i for i, s in enumerate(subs) if s not in test]
        te = [i for i, s in enumerate(subs) if s in test]
        Xtr = np.concatenate([feats[i] for i in tr]); ytr = np.concatenate([ys[i] for i in tr])
        Xte = np.concatenate([feats[i] for i in te]); yte = np.concatenate([ys[i] for i in te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
        if args.clf == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                                early_stopping=True, random_state=42)
        else:
            clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        acc = float((pred == yte).mean())
        rec = [float((pred[yte == c] == c).mean())
               for c in range(n_cls) if (yte == c).sum() > 0]
        bal_acc = float(np.mean(rec))  # macro-recall: honest under class imbalance
        accs.append(acc)
        baccs.append(bal_acc)
        pca = {labels[c]: round(float((pred[yte == c] == c).mean()), 3)
               for c in range(n_cls) if (yte == c).sum() > 0}
        print(f"  fold{fold}: acc={acc:.3f} bal_acc={bal_acc:.3f} "
              f"n_te_subj={len(te)} per_class={pca}", flush=True)
        rows.append({"fold": fold, "acc": acc, "bal_acc": bal_acc,
                     "n_te_subj": len(te), "per_class": pca})

    # subject-level metrics: each subject is one sample (mean predicted prob -> argmax).
    # Other probes report window-level; for mTBI the cohort is imbalanced per subject
    # so we also report the honest subject-level macro-recall.
    from sklearn.metrics import balanced_accuracy_score
    s_accs, s_baccs = [], []
    for fold in range(args.folds):
        test = set(uniq[fold::args.folds])
        tr = [i for i, s in enumerate(subs) if s not in test]
        te = [i for i, s in enumerate(subs) if s in test]
        Xtr = np.concatenate([feats[i] for i in tr]); ytr = np.concatenate([ys[i] for i in tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd
        if args.clf == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                                early_stopping=True, random_state=42)
        else:
            clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        yt, pt = [], []
        for i in te:
            p = clf.predict_proba((feats[i] - mu) / sd)  # [n_win, 2]
            yt.append(int(ys[i][0])); pt.append(int(np.argmax(p.mean(0))))
        yt, pt = np.array(yt), np.array(pt)
        s_accs.append(float((pt == yt).mean()))
        s_baccs.append(float(balanced_accuracy_score(yt, pt)))

    # majority-class baseline = most frequent class fraction over all test folds
    all_y = np.concatenate(ys)
    maj = float(np.bincount(all_y).max() / len(all_y))
    summary = {"task": "mtbi_binary", "probe": args.clf, "labels": labels,
               "n_subjects": len(uniq), "device": dev, "protocol": "grouped-5-fold",
               "folds": rows, "mean_acc": float(np.mean(accs)),
               "std_acc": float(np.std(accs)),
               "mean_bal_acc": float(np.mean(baccs)),
               "std_bal_acc": float(np.std(baccs)),
               "subject_mean_acc": float(np.mean(s_accs)),
               "subject_std_acc": float(np.std(s_accs)),
               "subject_mean_bal_acc": float(np.mean(s_baccs)),
               "subject_std_bal_acc": float(np.std(s_baccs)),
               "majority_baseline": maj,
               "class_counts": {labels[i]: int((all_y == i).sum())
                                for i in range(n_cls)}}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nmtbi_binary {args.clf}-probe: {np.mean(accs):.3f} +/- {np.std(accs):.3f} "
          f"(chance={1/n_cls:.3f}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
