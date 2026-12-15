"""Cross-dataset Parkinson diagnosis probe (ds002778 <-> ds003490).

ds002778 (UCSD PD rest, 31 subj) frozen MLP probe = 0.647 ± 0.112, finetune
0.627 ± 0.116 — both at/near majority baseline 0.662.  This script checks
whether that near-chance result is dataset-specific by probing a second,
independent PD-vs-CTL resting EEG corpus:

  * ds003490 (Cavanagh, UNM, CC0): 25 PD / 25 CTL, ~10 min rest @ 500 Hz.

Runs the exact same grouped-subject protocol as probe_parkinson.py:
  - frozen CBraMod features (cached in _featcache),
  - MLP probe, grouped (subject-level) 5-fold within each dataset,
  - plus cross-dataset transfer: train on one corpus, test on the other.

Usage:
  python3 src/probe_parkinson_cross.py --suffix-a '*_parkinson.npz' \
      --suffix-b '*_parkinson490.npz' --tag parkinson_cross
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


def load_corpus(processed_dir, suffix, backbone, dev, bs):
    """Return (subs, groups, feats, ys)."""
    files = sorted(glob.glob(os.path.join(processed_dir, suffix)))
    if not files:
        raise SystemExit(f"no {suffix} in {processed_dir}")
    subs, groups, feats, ys = [], [], [], []
    for f in files:
        base = f[:-4]
        if not os.path.exists(base + ".X.npy"):
            d = np.load(f, allow_pickle=True)
            np.save(base + ".X.npy", d["X"].astype(np.float16))
            np.save(base + ".y.npy", d["y"].astype(np.int64))
            json.dump(json.loads(str(d["meta"])), open(base + ".json", "w"))
        X = np.load(base + ".X.npy", mmap_mode="r")
        y = np.load(base + ".y.npy")
        meta = json.load(open(base + ".json"))
        cache = os.path.join(CACHE, os.path.basename(base) + ".npy")
        if os.path.exists(cache):
            F = np.load(cache)
        else:
            print(f"   extracting {meta['subject']} ({meta['group']}, {len(X)} win)",
                  flush=True)
            F = extract(X, backbone, dev, bs, tag=meta["subject"])
            np.save(cache, F)
        feats.append(F)
        ys.append(y)
        subs.append(meta["subject"])
        groups.append(meta.get("group", ""))
        print(f"   {meta['subject']} ({meta['group']}): feat {F.shape}", flush=True)
    return subs, groups, feats, ys


def grouped_cv(subs, feats, ys, folds=5, labels=("control", "parkinson")):
    """Grouped (subject-level) K-fold MLP probe; returns list of fold dicts."""
    from sklearn.neural_network import MLPClassifier
    uniq = sorted(set(subs))
    accs, baccs, rows = [], [], []
    for fold in range(folds):
        test = set(uniq[fold::folds])
        tr = [i for i, s in enumerate(subs) if s not in test]
        te = [i for i, s in enumerate(subs) if s in test]
        Xtr = np.concatenate([feats[i] for i in tr]); ytr = np.concatenate([ys[i] for i in tr])
        Xte = np.concatenate([feats[i] for i in te]); yte = np.concatenate([ys[i] for i in te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
        clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                            early_stopping=True, random_state=42)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        acc = float((pred == yte).mean())
        rec = [float((pred[yte == c] == c).mean())
               for c in range(2) if (yte == c).sum() > 0]
        bal_acc = float(np.mean(rec))
        accs.append(acc); baccs.append(bal_acc)
        pca = {labels[c]: round(float((pred[yte == c] == c).mean()), 3)
               for c in range(2) if (yte == c).sum() > 0}
        print(f"  fold{fold}: acc={acc:.3f} bal_acc={bal_acc:.3f} "
              f"n_te_subj={len(te)} per_class={pca}", flush=True)
        rows.append({"fold": fold, "acc": acc, "bal_acc": bal_acc,
                     "n_te_subj": len(te), "per_class": pca})
    return rows, uniq, np.mean(accs), np.std(accs), np.mean(baccs), np.std(baccs)


def holdout_transfer(tr_subs, tr_feats, tr_ys, te_subs, te_feats, te_ys,
                     labels=("control", "parkinson")):
    """Train MLP on corpus A, evaluate per-subject on corpus B."""
    from sklearn.neural_network import MLPClassifier
    Xtr = np.concatenate(tr_feats); ytr = np.concatenate(tr_ys)
    Xte = np.concatenate(te_feats); yte = np.concatenate(te_ys)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                        early_stopping=True, random_state=42)
    clf.fit((Xtr - mu) / sd, ytr)
    pred = clf.predict((Xte - mu) / sd)
    acc = float((pred == yte).mean())
    rec = [float((pred[yte == c] == c).mean())
           for c in range(2) if (yte == c).sum() > 0]
    bal_acc = float(np.mean(rec))
    pca = {labels[c]: round(float((pred[yte == c] == c).mean()), 3)
           for c in range(2) if (yte == c).sum() > 0}
    print(f"  transfer: n_te={len(yte)} acc={acc:.3f} bal_acc={bal_acc:.3f} "
          f"per_class={pca}", flush=True)
    return {"n_train_subj": len(tr_subs), "n_te_subj": len(te_subs),
            "acc": acc, "bal_acc": bal_acc, "per_class": pca}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--suffix-a", default="*_parkinson.npz", help="corpus A (ds002778)")
    ap.add_argument("--suffix-b", default="*_parkinson490.npz", help="corpus B (ds003490)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--tag", default="parkinson_cross")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    dev = device()
    print(f"device={dev}", flush=True)

    backbone = CBraMod(n_chans=19, n_outputs=2, n_times=6000).to(dev)
    backbone.load_state_dict(load_file(WEIGHTS), strict=False)

    subsA, grpA, featsA, ysA = load_corpus(
        args.processed_dir, args.suffix_a, backbone, dev, args.bs)
    subsB, grpB, featsB, ysB = load_corpus(
        args.processed_dir, args.suffix_b, backbone, dev, args.bs)
    print(f"corpus A (ds002778): {len(subsA)} subj; "
          f"corpus B (ds003490): {len(subsB)} subj", flush=True)

    rowsA, uniqA, ma, sa, mba, sba = grouped_cv(subsA, featsA, ysA, args.folds)
    rowsB, uniqB, mb_, sb_, mbb, sbb = grouped_cv(subsB, featsB, ysB, args.folds)

    t1 = holdout_transfer(subsA, featsA, ysA, subsB, featsB, ysB)
    t2 = holdout_transfer(subsB, featsB, ysB, subsA, featsA, ysA)

    summary = {"task": "parkinson_binary", "probe": "mlp", "protocol": "grouped-5-fold + holdout transfer",
               "device": dev,
               "corpus_A": {"suffix": args.suffix_a, "n_subjects": len(uniqA),
                            "mean_acc": ma, "std_acc": sa,
                            "mean_bal_acc": mba, "std_bal_acc": sba,
                            "folds": rowsA},
               "corpus_B": {"suffix": args.suffix_b, "n_subjects": len(uniqB),
                            "mean_acc": mb_, "std_acc": sb_,
                            "mean_bal_acc": mbb, "std_bal_acc": sbb,
                            "folds": rowsB},
               "transfer_A_to_B": t1, "transfer_B_to_A": t2}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nparkinson_cross: A bal={mba:.3f}+/-{sba:.3f}, "
          f"B bal={mbb:.3f}+/-{sbb:.3f}, A->B={t1['bal_acc']:.3f}, "
          f"B->A={t2['bal_acc']:.3f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
