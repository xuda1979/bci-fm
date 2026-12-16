"""Frozen CBraMod feature extraction + probe for OpenNeuro ds003478 depression
(rest-EEG; Leenings 2021).

Two output tasks from one corpus, same frozen backbone:
  1. binary:  Current-MDD (SCID) vs never-depressed control  (grouped 5-fold)
  2. dimensional:  BDI-II continuous severity regression (grouped k-fold + LOSO)

All windows from a subject share the same label, so folds split by subject.
Usage:
  python3 src/probe_dep.py --suffix "*_dep.npz" --tag dep_probe
  python3 src/probe_dep.py --suffix "*_dep.npz" --tag dep_bdi --task bdi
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


def run_binary(files, backbone, dev, args):
    subs, feats, ys = [], [], []
    for f in files:
        base = f[:-4]
        X = np.load(base + ".X.npy", mmap_mode="r")
        y = np.load(base + ".y.npy")
        meta = json.load(open(base + ".json"))
        if not meta.get("scid_clean", True) or y[0] < 0:
            print(f"   {meta['subject']} ({meta['group']}): not SCID-clean, "
                  f"skip binary task", flush=True)
            continue
        cache = os.path.join(CACHE, os.path.basename(base) + ".npy")
        if os.path.exists(cache):
            F = np.load(cache)
        else:
            print(f"   extracting {meta['subject']} ({meta['group']}, {len(X)} win)",
                  flush=True)
            F = extract(X, backbone, dev, args.bs, tag=meta["subject"])
            np.save(cache, F)
        feats.append(F); ys.append(y); subs.append(meta["subject"])
        print(f"   {meta['subject']} ({meta['group']}): feat {F.shape}", flush=True)

    labels = json.load(open(files[0][:-4] + ".json"))["labels"]
    n_cls = len(labels)
    uniq = sorted(set(subs))
    # Stratified grouped folds: interleave subjects within each class so every
    # test fold keeps a class mixture (plain sorted-slice folds can degenerate
    # to single-class test sets with small N).
    from collections import defaultdict
    by_class = defaultdict(list)
    for i, s in enumerate(subs):
        by_class[int(ys[i][0])].append(s)
    fold_of = {}
    for slist in by_class.values():
        for j, s in enumerate(sorted(set(slist))):
            fold_of[s] = j % args.folds
    accs, baccs, rows = [], [], []
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    for fold in range(args.folds):
        test = {s for s in uniq if fold_of[s] == fold}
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
        bal_acc = float(np.mean(rec))
        accs.append(acc); baccs.append(bal_acc)
        pca = {labels[c]: round(float((pred[yte == c] == c).mean()), 3)
               for c in range(n_cls) if (yte == c).sum() > 0}
        print(f"  fold{fold}: acc={acc:.3f} bal_acc={bal_acc:.3f} "
              f"n_te_subj={len(te)} per_class={pca}", flush=True)
        rows.append({"fold": fold, "acc": acc, "bal_acc": bal_acc,
                     "n_te_subj": len(te), "per_class": pca})

    all_y = np.concatenate(ys)
    maj = float(np.bincount(all_y).max() / len(all_y))
    summary = {"task": "depression_binary", "probe": args.clf, "labels": labels,
               "n_subjects": len(uniq), "device": dev, "protocol": "grouped-5-fold",
               "folds": rows, "mean_acc": float(np.mean(accs)),
               "std_acc": float(np.std(accs)),
               "mean_bal_acc": float(np.mean(baccs)),
               "std_bal_acc": float(np.std(baccs)),
               "majority_baseline": maj,
               "class_counts": {labels[i]: int((all_y == i).sum())
                                for i in range(n_cls)}}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\ndepression_binary {args.clf}-probe: acc={np.mean(accs):.3f} "
          f"bal={np.mean(baccs):.3f} (chance=0.500) -> {out}", flush=True)


def run_bdi(files, backbone, dev, args):
    """Grouped-k-fold / LOSO Ridge regression of pooled features -> BDI-II."""
    from sklearn.linear_model import Ridge
    subs, feats, bdis, per_subj = [], [], [], {}
    for f in files:
        base = f[:-4]
        X = np.load(base + ".X.npy", mmap_mode="r")
        meta = json.load(open(base + ".json"))
        cache = os.path.join(CACHE, os.path.basename(base) + ".npy")
        if os.path.exists(cache):
            F = np.load(cache)
        else:
            print(f"   extracting {meta['subject']} ({len(X)} win)", flush=True)
            F = extract(X, backbone, dev, args.bs, tag=meta["subject"])
            np.save(cache, F)
        sid = meta["subject"]
        bdi = meta.get("bdi", float("nan"))
        if not np.isfinite(bdi):
            print(f"   {sid}: BDI missing, skip", flush=True)
            continue
        feats.append(F); subs.append(sid)
        bdis.append(np.full(len(F), bdi, dtype=np.float32))
        per_subj[sid] = bdi
        print(f"   {sid}: BDI {bdi}, feat {F.shape}", flush=True)

    uniq = sorted(set(subs))
    # Stratified grouped folds for regression: sort unique subjects by BDI and
    # interleave so every fold spans the severity range (plain subject-id
    # slicing correlates fold assignment with acquisition order).
    ranked = sorted(uniq, key=lambda s: per_subj[s])
    fold_of = {s: j % args.folds for j, s in enumerate(ranked)}
    r_pears, r_spear, rows = [], [], []
    for fold in range(args.folds):
        test = {s for s in uniq if fold_of[s] == fold}
        tr = [i for i, s in enumerate(subs) if s not in test]
        te = [i for i, s in enumerate(subs) if s in test]
        Xtr = np.concatenate([feats[i] for i in tr]); ytr = np.concatenate([bdis[i] for i in tr])
        Xte = np.concatenate([feats[i] for i in te]); yte = np.concatenate([bdis[i] for i in te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
        clf = Ridge(alpha=args.ridge)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        r = float(np.corrcoef(pred, yte)[0, 1])
        r_pears.append(r)
        from scipy.stats import spearmanr
        r_spear.append(float(spearmanr(pred, yte).correlation))
        rows.append({"fold": fold, "pearson_r": r, "n_te_subj": len(te)})
        print(f"  fold{fold}: pearson_r={r:.3f} n_te_subj={len(te)}", flush=True)

    summary = {"task": "depression_bdi_regression", "probe": "ridge",
               "n_subjects": len(uniq), "device": dev, "protocol": "grouped-5-fold",
               "ridge_alpha": args.ridge, "folds": rows,
               "mean_pearson_r": float(np.mean(r_pears)),
               "std_pearson_r": float(np.std(r_pears)),
               "mean_spearman_r": float(np.mean(r_spear)),
               "bdi_range": [float(min(per_subj.values())), float(max(per_subj.values()))],
               "bdi_by_subject": per_subj}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\ndepression_bdi_regression ridge-probe: r={np.mean(r_pears):.3f} "
          f"+/- {np.std(r_pears):.3f} (chance=0.000) -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tag", default="dep_probe")
    ap.add_argument("--clf", default="mlp", choices=["lr", "mlp"])
    ap.add_argument("--task", default="binary", choices=["binary", "bdi"])
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--suffix", default="*_dep.npz")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    dev = device()
    print(f"device={dev}", flush=True)

    files = sorted(glob.glob(os.path.join(args.processed_dir, args.suffix)))
    if not files:
        raise SystemExit(f"no {args.suffix} found")
    backbone = CBraMod(n_chans=19, n_outputs=2, n_times=6000).to(dev)
    backbone.load_state_dict(load_file(WEIGHTS), strict=False)

    for f in files:
        base = f[:-4]
        if not os.path.exists(base + ".X.npy"):
            d = np.load(f, allow_pickle=True)
            np.save(base + ".X.npy", d["X"].astype(np.float16))
            np.save(base + ".y.npy", d["y"].astype(np.int64))
            json.dump(json.loads(str(d["meta"])), open(base + ".json", "w"))

    if args.task == "bdi":
        run_bdi(files, backbone, dev, args)
    else:
        run_binary(files, backbone, dev, args)


if __name__ == "__main__":
    main()
