"""EEGNetv4 from-scratch baseline on eegmi motor imagery EEG (ds004362),
imagined left fist vs imagined right fist 2-class.

Same protocol as src/probe_eegmi.py: subject-disjoint grouped CV
(uniq[fold::folds]), per-fold per-class balance metric, 1-s windows
(200 samples @ 200 Hz) matching CBraMod n_times=200, so the from-scratch
CNN is directly comparable to the frozen CBraMod probe
(results/eegmi_probe.json).

109 subjects (PhysioNet eegmmidb BIDS conversion); imagery runs 4/8/12,
T1 = left fist vs T2 = right fist, T0 fixation rest excluded.

Usage:
  python3 src/baseline_eegnet_eegmi.py --folds 5 --epochs 20
"""
import argparse
import json
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

import torch
from torch.utils.data import Dataset, DataLoader
from braindecode.models import EEGNet

from baseline_eegnet import zscore_per_epoch, trim_to_patch

RESULTS_DIR = "results"
NPZ = "data/processed_unified/eegmi.npz"
LABELS = ["left_fist", "right_fist"]


class SubjDS(Dataset):
    def __init__(self, X, y, idx):
        self.X, self.y, self.idx = X, y, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return torch.from_numpy(np.asarray(self.X[j], dtype=np.float32)), int(self.y[j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=500,
                    help="cap training batches per epoch; keeps "
                         "wall time feasible, folds/metrics unchanged)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="eegnet_eegmi")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={dev}", flush=True)

    d = np.load(NPZ, mmap_mode="r", allow_pickle=True)
    X = d["x"]  # float16 memmap
    y = d["y"].astype(np.int64)
    groups = np.asarray([str(g) for g in d["groups"]])
    n_ch, n_times = X.shape[1], X.shape[2]
    X = trim_to_patch(X, 200)
    n_cls = len(LABELS)

    subs = groups
    uniq = sorted(set(subs.tolist()))
    total = len(y)
    print(f"{len(uniq)} subjects, {total} windows, n_ch={n_ch} n_times={n_times} "
          f"n_cls={n_cls} class_dist={np.bincount(y).tolist()}", flush=True)

    fold_res = []
    for fold in range(args.folds):
        test_s = set(uniq[fold::args.folds])
        te_idx = np.where(np.isin(subs, list(test_s)))[0]
        tr_idx = np.where(~np.isin(subs, list(test_s)))[0]

        tr_ld = DataLoader(SubjDS(X, y, tr_idx), batch_size=args.batch_size,
                           shuffle=True, num_workers=0)
        te_ld = DataLoader(SubjDS(X, y, te_idx), batch_size=args.batch_size * 2,
                           shuffle=False, num_workers=0)

        model = EEGNet(n_chans=n_ch, n_outputs=n_cls, n_times=n_times,
                       final_conv_length="auto", drop_prob=0.25).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        crit = torch.nn.CrossEntropyLoss()
        for ep in range(args.epochs):
            model.train()
            steps = 0
            for xb, yb in tr_ld:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
                steps += 1
                if args.max_steps and steps >= args.max_steps:
                    break
            if ep % 5 == 0 or ep == 1:
                print(f"    fold{fold} ep{ep+1}/{args.epochs} steps={steps}", flush=True)

        model.eval()
        preds_all, ys_all = [], []
        with torch.no_grad():
            for xb, yb in te_ld:
                pred = model(xb.to(dev)).argmax(-1).cpu().numpy()
                preds_all.append(pred)
                ys_all.append(yb.numpy())
        pred_c = np.concatenate(preds_all)
        y_c = np.concatenate(ys_all)
        acc = float((pred_c == y_c).mean())
        bals = [float((pred_c[y_c == c] == c).mean()) for c in range(n_cls) if (y_c == c).sum() > 0]
        bal = float(np.mean(bals))
        pca = {LABELS[c]: round(float((pred_c[y_c == c] == c).mean()), 3)
               for c in range(n_cls) if (y_c == c).sum() > 0}
        print(f"  fold{fold}: acc={acc:.3f} bal={bal:.3f} n_te={len(y_c)} per_class={pca}", flush=True)
        fold_res.append([fold, acc, bal, pca])

    accs = [r[1] for r in fold_res]
    bals = [r[2] for r in fold_res]
    summary = {"task": "eegmi_mi", "model": "EEGNet from scratch",
               "protocol": f"grouped {args.folds}-fold, subject disjoint",
               "labels": LABELS, "n_subjects": len(uniq), "n_windows": int(total),
               "device": str(dev), "epochs": args.epochs, "folds": fold_res,
               "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
               "mean_bal_acc": float(np.mean(bals)), "std_bal_acc": float(np.std(bals))}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nEEGNet eegmi ({len(uniq)} subj, {total} win): "
          f"acc {np.mean(accs):.3f} +/- {np.std(accs):.3f} | bal {np.mean(bals):.3f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
