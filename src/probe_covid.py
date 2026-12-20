"""Frozen CBraMod probe on COVID-19 survivors vs controls resting EEG (ds009198).

Same protocol as other datasets: subject-disjoint grouped CV over 1 s windows
(200 samples), features = CBraMod-19ch 200-sample window -> global mean/std/max
pool of the dict['features'] [B,19,4,200] feature map -> LR/MLP. Directly comparable to
results/covid_probe.json counterparts (EEGNet from scratch, finetune).

ds009198 groups (participants.tsv): covid (87) vs control (86).

Usage:
  python3 src/probe_covid.py --folds 5 --clf lr --tag covid_probe
"""
import argparse
import json
import os
import time

import numpy as np

import torch
from braindecode.models import CBraMod
from safetensors.torch import load_file

RESULTS_DIR = "results"
NPZ = "data/processed_unified/covid.npz"
LABELS = ["Control", "Covid"]

WEIGHTS = "models/model.safetensors"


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
            if (i // bs) % 100 == 0:
                print(f"      {tag} {i}/{n} ({time.time()-t0:.0f}s)", flush=True)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--clf", default="lr", choices=["lr", "mlp"])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--tag", default="covid_probe")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    dev = device()

    d = np.load(NPZ, allow_pickle=True)
    X = np.load(NPZ, allow_pickle=True)["x"]
    y = d["y"].astype(np.int64)
    groups = np.asarray([str(g) for g in d["groups"]])
    del d

    n_cls = len(LABELS)
    n_sub = len(set(groups.tolist()))
    print(f"device={dev} n_sub={n_sub} trials={len(y)} classes={np.bincount(y).tolist()}",
          flush=True)

    cache = os.path.join(RESULTS_DIR, "_featcache", f"covid_{args.tag}.npy")
    if not args.no_cache and os.path.exists(cache):
        F = np.load(cache)
        print(f"cached features {F.shape}", flush=True)
    else:
        backbone = CBraMod(n_chans=19, n_outputs=2, n_times=X.shape[-1])
        backbone.load_state_dict(load_file(WEIGHTS), strict=False)
        print(f"  loaded pretrained CBraMod from {WEIGHTS}", flush=True)
        backbone = backbone.to(dev).eval()
        F = extract(X, backbone, dev, args.bs, tag="covid")
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.save(cache, F)
        del X
    print(f"feat {F.shape}, classes {np.bincount(y)}, subjects {n_sub}", flush=True)

    uniq = sorted(set(groups.tolist()))
    accs, bal_accs, folds = [], [], []
    for fold in range(args.folds):
        test = set(uniq[fold::args.folds])
        tr = [i for i, s in enumerate(groups) if s not in test]
        te = [i for i, s in enumerate(groups) if s in test]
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
        bals = [float((pred[yte == c] == c).mean()) for c in range(n_cls) if (yte == c).sum() > 0]
        bal = float(np.mean(bals))
        accs.append(acc)
        bal_accs.append(bal)
        pca = {LABELS[c]: round(float((pred[yte == c] == c).mean()), 3)
               for c in range(n_cls) if (yte == c).sum() > 0}
        print(f"  fold{fold}: acc={acc:.3f} bal={bal:.3f} n_te={len(yte)} per_class={pca}",
              flush=True)
        folds.append((fold, acc, bal, pca))

    summary = {"task": "covid19_binary", "probe": args.clf, "labels": LABELS,
               "n_subjects": n_sub, "n_trials": int(len(y)), "device": dev,
               "folds": folds, "mean_acc": float(np.mean(accs)),
               "std_acc": float(np.std(accs)),
               "mean_bal_acc": float(np.mean(bal_accs)),
               "std_bal_acc": float(np.std(bal_accs))}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\ncovid19_binary {args.clf}-probe: acc {np.mean(accs):.3f} +/- {np.std(accs):.3f} "
          f"| bal {np.mean(bal_accs):.3f} +/- {np.std(bal_accs):.3f} -> {out}")


if __name__ == "__main__":
    main()
