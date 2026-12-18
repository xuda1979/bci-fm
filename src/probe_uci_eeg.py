"""Frozen CBraMod feature extraction + linear/MLP probe for UCI EEG alcohol.

Same protocol as probe_sleep.py: run the pretrained CBraMod forward once over
every 1s trial, pool features, cache, then leave-subjects-out CV.

Usage:
  python3 src/probe_uci_eeg.py --processed-dir data/processed_unified --folds 5
"""
import argparse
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


def extract(Xmmap, backbone, dev, bs=64, tag=""):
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
            if (i // bs) % 50 == 0:
                print(f"      {tag} {i}/{n} ({time.time()-t0:.0f}s)", flush=True)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--tag", default="uci_eeg_probe")
    ap.add_argument("--clf", default="lr", choices=["lr", "mlp"])
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    dev = device()
    print(f"device={dev}", flush=True)

    f = os.path.join(args.processed_dir, "122_uci_eeg.npz")
    d = np.load(f, allow_pickle=True)
    X = d["x"].astype(np.float32)          # (11057, 19, 200)
    y = d["y"].astype(np.int64)
    groups = d["groups"]                    # subject ids (object array)
    del d
    n_times = X.shape[-1]
    backbone = CBraMod(n_chans=19, n_outputs=2, n_times=n_times).to(dev)
    backbone.load_state_dict(load_file(WEIGHTS), strict=False)
    print(f"backbone loaded, n_times={n_times}", flush=True)

    cache = os.path.join(CACHE, "uci_eeg_all.npy")
    if os.path.exists(cache):
        F = np.load(cache)
    else:
        print("   extracting features over 11057 trials", flush=True)
        F = extract(X, backbone, dev, args.bs, tag="uci")
        np.save(cache, F)
    del X
    n_sub = len(set(str(g) for g in groups))
    print(f"feat {F.shape}, classes {np.bincount(y)}, subjects {n_sub}", flush=True)

    labels = ["control", "alcoholic"]
    n_cls = 2
    uniq = sorted(set(str(g) for g in groups))
    accs, all_pred = [], []
    for fold in range(args.folds):
        test = set(uniq[fold::args.folds])
        tr = [i for i, s in enumerate(groups) if str(s) not in test]
        te = [i for i, s in enumerate(groups) if str(s) in test]
        Xtr, ytr = F[tr], y[tr]
        Xte, yte = F[te], y[te]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd
        if args.clf == "mlp":
            from sklearn.neural_network import MLPClassifier
            clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, early_stopping=True,
                                random_state=42)
        else:
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(max_iter=2000, n_jobs=-1)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        acc = float((pred == yte).mean())
        accs.append(acc)
        pca = {labels[c]: round(float((pred[yte == c] == c).mean()), 3)
               for c in range(n_cls) if (yte == c).sum() > 0}
        print(f"  fold{fold}: acc={acc:.3f} n_te={len(yte)} per_class={pca}", flush=True)
        all_pred.append((fold, acc, pca))

    summary = {"task": "uci_eeg_alcohol", "probe": args.clf, "labels": labels,
               "n_subjects": n_sub, "n_trials": int(len(y)), "device": dev,
               "folds": all_pred, "mean_acc": float(np.mean(accs)),
               "std_acc": float(np.std(accs))}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nuci_eeg_alcohol {args.clf}-probe: {np.mean(accs):.3f} +/- {np.std(accs):.3f} -> {out}")


if __name__ == "__main__":
    main()
