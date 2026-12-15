"""Frozen CBraMod feature extraction + probe for CHB-MIT seizure detection.

Same foundation-model linear-probe protocol as probe_sleep.py: run the
pretrained CBraMod forward ONCE, pool [B,19,P,D] -> [B,3D], cache, then train
a cheap classifier under leave-one-subject-out CV.  Seizure positives are rare
and imbalanced, so we report class-balanced metrics (balanced accuracy, AUC,
sensitivity/specificity) rather than raw accuracy.

Usage:
  python3 src/probe_seizure.py --processed-dir data/processed_unified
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
    """[B, C, P, D] -> concatenated global mean/std/max over (C,P): [B, 3D]."""
    f = feats.float()
    mean = f.mean(dim=(1, 2))
    std = f.std(dim=(1, 2))
    mx = f.amax(dim=(1, 2))
    return torch.cat([mean, std, mx], dim=-1)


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
            if (i // bs) % 200 == 0:
                print(f"      {tag} {i}/{n} ({time.time()-t0:.0f}s)", flush=True)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tag", default="seizure_probe")
    ap.add_argument("--clf", default="mlp", choices=["lr", "mlp"])
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    dev = device()
    print(f"device={dev}", flush=True)

    files = sorted(glob.glob(os.path.join(args.processed_dir, "*_seizure.npz")))
    if not files:
        raise SystemExit("no *_seizure.npz found")
    backbone = CBraMod(n_chans=19, n_outputs=2, n_times=800).to(dev)
    backbone.load_state_dict(load_file(WEIGHTS), strict=False)

    # convert npz -> mmap (.X.npy/.y.npy/.json) so extraction streams
    for f in files:
        base = f[:-4]
        if not os.path.exists(base + ".X.npy"):
            d = np.load(f, allow_pickle=True)
            X = d["X"].astype(np.float16)
            y = d["y"].astype(np.int64)
            meta = json.loads(str(d["meta"]))
            np.save(base + ".X.npy", X)
            np.save(base + ".y.npy", y)
            json.dump(meta, open(base + ".json", "w"))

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
            print(f"   extracting {meta['subject']} ({len(X)} win)", flush=True)
            F = extract(X, backbone, dev, args.bs, tag=meta["subject"])
            np.save(cache, F)
        feats.append(F)
        ys.append(y)
        subs.append(meta["subject"])
        print(f"   {meta['subject']}: feat {F.shape}, seizure={int(y.sum())}/{len(y)}", flush=True)

    labels = json.load(open(files[0][:-4] + ".json"))["labels"]

    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
    from sklearn.neural_network import MLPClassifier
    from sklearn.linear_model import LogisticRegression

    uniq = sorted(set(subs))
    rows = []
    for s in uniq:
        te = [i for i, x in enumerate(subs) if x == s]
        tr = [i for i, x in enumerate(subs) if x != s]
        Xtr = np.concatenate([feats[i] for i in tr]); ytr = np.concatenate([ys[i] for i in tr])
        Xte = np.concatenate([feats[i] for i in te]); yte = np.concatenate([ys[i] for i in te])
        if yte.sum() == 0:
            print(f"  LOSO {s}: no seizure windows in test, skip", flush=True)
            continue
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
        if args.clf == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=200,
                                early_stopping=True, random_state=42)
        else:
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)
        clf.fit(Xtr, ytr)
        # operating threshold: best balanced accuracy on train
        ptr = clf.predict_proba(Xtr)[:, 1]
        thr = 0.5
        best = -1
        for t in np.linspace(0.05, 0.95, 19):
            b = balanced_accuracy_score(ytr, (ptr >= t).astype(int))
            if b > best:
                best, thr = b, t
        pte = clf.predict_proba(Xte)[:, 1]
        pred = (pte >= thr).astype(int)
        try:
            auc = float(roc_auc_score(yte, pte))
        except ValueError:
            auc = float("nan")
        ba = float(balanced_accuracy_score(yte, pred))
        cm = confusion_matrix(yte, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) else float("nan")
        spec = float(tn / (tn + fp)) if (tn + fp) else float("nan")
        print(f"  LOSO {s}: n_te={len(yte)} seiz={int(yte.sum())} "
              f"auc={auc:.3f} bal_acc={ba:.3f} sens={sens:.3f} spec={spec:.3f} thr={thr:.2f}",
              flush=True)
        rows.append({"subject": s, "n_te": int(len(yte)), "n_seiz": int(yte.sum()),
                     "auc": auc, "bal_acc": ba, "sens": sens, "spec": spec, "thr": float(thr)})

    aucs = [r["auc"] for r in rows if not np.isnan(r["auc"])]
    bas = [r["bal_acc"] for r in rows]
    senss = [r["sens"] for r in rows if not np.isnan(r["sens"])]
    specs = [r["spec"] for r in rows if not np.isnan(r["spec"])]
    summary = {
        "task": "seizure_binary", "probe": args.clf, "labels": labels,
        "protocol": "leave-one-subject-out", "n_subjects": len(rows),
        "device": dev, "folds": rows,
        "mean_auc": float(np.mean(aucs)),
        "mean_bal_acc": float(np.mean(bas)),
        "mean_sens": float(np.mean(senss)) if senss else float("nan"),
        "mean_spec": float(np.mean(specs)) if specs else float("nan"),
    }
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nseizure {args.clf}-probe LOSO: AUC={summary['mean_auc']:.3f} "
          f"bal_acc={summary['mean_bal_acc']:.3f} sens={summary['mean_sens']:.3f} "
          f"spec={summary['mean_spec']:.3f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
