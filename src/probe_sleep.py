"""Frozen CBraMod feature extraction + linear/MLP probe for sleep staging.

Fast, standard "foundation-model linear probe" evaluation (cf. LaBraM/BIOT):
run the pretrained CBraMod forward ONCE over every window in eval mode,
pool the [B,19,n_patch,d] features to a compact vector, cache, then train a
cheap classifier under leave-subjects-out CV.  Gives a real cross-subject
number in minutes without backprop through the 19M-param backbone.

Usage:
  python3 src/probe_sleep.py --processed-dir data/processed_unified --folds 5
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
            if dev == "npu":
                xb = xb.npu()
            else:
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
    ap.add_argument("--tag", default="sleep_probe")
    ap.add_argument("--clf", default="mlp", choices=["lr", "mlp"])
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    dev = device()
    print(f"device={dev}", flush=True)

    files = sorted(glob.glob(os.path.join(args.processed_dir, "*_sleep.npz")))
    n_times = 6000                                  # fixed 30 s @ 200 Hz windows
    backbone = CBraMod(n_chans=19, n_outputs=2, n_times=n_times).to(dev)
    backbone.load_state_dict(load_file(WEIGHTS), strict=False)

    subs, feats, ys = [], [], []
    for f in files:
        base = f[:-4]
        d = np.load(f, allow_pickle=True)
        X = d["X"].astype(np.float16)     # [n,19,6000] float16 -> streamed in batches
        y = d["y"].astype(np.int64)
        meta = json.loads(str(d["meta"]))
        del d
        n_times = X.shape[-1]
        # backbone was built for 6000; variable lengths are fine (return_features)
        cache = os.path.join(CACHE, os.path.basename(base) + ".npy")
        if os.path.exists(cache):
            F = np.load(cache)
        else:
            print(f"   extracting {meta['subject']} ({len(X)} win)", flush=True)
            F = extract(X, backbone, dev, args.bs, tag=meta["subject"])
            np.save(cache, F)
        del X
        feats.append(F)
        ys.append(y)
        subs.append(meta["subject"])
        print(f"   {meta['subject']}: feat {F.shape}, classes {np.bincount(y)}", flush=True)

    labels = json.loads(str(np.load(files[0], allow_pickle=True)["meta"]))["labels"]
    n_cls = len(labels)
    uniq = sorted(set(subs))
    accs, all_pred = [], []
    for fold in range(args.folds):
        test = set(uniq[fold::args.folds])
        tr = [i for i, s in enumerate(subs) if s not in test]
        te = [i for i, s in enumerate(subs) if s in test]
        Xtr = np.concatenate([feats[i] for i in tr]); ytr = np.concatenate([ys[i] for i in tr])
        Xte = np.concatenate([feats[i] for i in te]); yte = np.concatenate([ys[i] for i in te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
        if args.clf == "mlp":
            from sklearn.neural_network import MLPClassifier
            clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, early_stopping=True,
                                random_state=42)
        else:
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(max_iter=2000, n_jobs=-1, multi_class="auto")
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        acc = float((pred == yte).mean())
        accs.append(acc)
        # per-class
        pca = {labels[c]: round(float((pred[yte == c] == c).mean()), 3)
               for c in range(n_cls) if (yte == c).sum() > 0}
        print(f"  fold{fold}: acc={acc:.3f} n_te={len(yte)} per_class={pca}", flush=True)
        all_pred.append((fold, acc, pca))

    summary = {"task": "sleep_stage5", "probe": args.clf, "labels": labels,
               "n_subjects": len(uniq), "device": dev, "folds": all_pred,
               "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs))}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nsleep_stage5 {args.clf}-probe: {np.mean(accs):.3f} +/- {np.std(accs):.3f} -> {out}")


if __name__ == "__main__":
    main()
