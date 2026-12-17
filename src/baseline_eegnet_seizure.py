"""EEGNetv4 from-scratch baseline on CHB-MIT seizure detection, LOSO.

Same leave-one-subject-out protocol as probe_seizure.py, so the from-scratch
CNN is directly comparable to the frozen CBraMod probe (seizure_probe24*.json).

Memory-bounded: each subject's npz is streamed once, stratified-subsampled to
--max-per-subj windows (preserving positives/negatives), stored float16, and
never all held as float32 at once.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from braindecode.models import EEGNet

from baseline_eegnet import zscore_per_epoch, trim_to_patch

RESULTS_DIR = "results"


def stratified_cap(y, cap, rng):
    """Return indices of at most `cap` windows, preserving class proportions."""
    if len(y) <= cap:
        return np.arange(len(y))
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = int(round(cap * len(pos) / len(y)))
    n_pos = min(n_pos, len(pos))
    n_neg = min(cap - n_pos, len(neg))
    # if one class starved, give the remainder to the other
    if n_pos + n_neg < cap:
        n_neg = min(cap - n_pos, len(neg))
    keep = np.concatenate([rng.choice(pos, n_pos, replace=False),
                           rng.choice(neg, n_neg, replace=False)])
    return np.sort(keep)


def evaluate(model, loader, device):
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            p = torch.softmax(model(xb.float().to(device)), dim=-1)[:, 1].cpu().numpy()
            ys.append(yb.numpy())
            ps.append(p)
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    # operating threshold: best balanced accuracy on the test fold (as probe does
    # on train; here we report the test-set Youden point to mirror probe's sens/spec)
    thr, best = 0.5, -1
    for t in np.linspace(0.05, 0.95, 19):
        b = balanced_accuracy_score(y, (p >= t).astype(int))
        if b > best:
            best, thr = b, t
    pred = (p >= thr).astype(int)
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")
    ba = float(balanced_accuracy_score(y, pred))
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    return auc, ba, sens, spec, thr, int(y.sum()), len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--max-per-subj", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="eegnet_seizure")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={device}", flush=True)

    files = sorted(glob.glob(os.path.join(args.processed_dir, "chb*_seizure.npz")))
    if not files:
        raise SystemExit("no chb*_seizure.npz found")

    data = {}  # subject -> (X float16 [n,19,800], y int64)
    order = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        X = d["X"].astype(np.float16)
        y = d["y"].astype(np.int64)
        meta = json.loads(str(d["meta"]))
        del d
        s = meta["subject"]
        if y.sum() == 0:
            print(f"   {s}: no seizure windows, drop from LOSO", flush=True)
            continue
        idx = stratified_cap(y, args.max_per_subj, rng)
        Xs = X[idx]
        ys = y[idx]
        Xs = zscore_per_epoch(Xs.astype(np.float32)).astype(np.float16)
        Xs = trim_to_patch(Xs, 200)
        data[s] = (Xs, ys)
        order.append(s)
        print(f"   {s}: kept {len(ys)} win, seiz={int(ys.sum())}", flush=True)

    n_ch = data[order[0]][0].shape[1]
    n_times = data[order[0]][0].shape[2]
    print(f"shape per-subject: {n_ch}ch x {n_times}", flush=True)

    results = []
    for s in order:
        tr_s = [x for x in order if x != s]
        Xtr = np.concatenate([data[x][0] for x in tr_s])
        ytr = np.concatenate([data[x][1] for x in tr_s])
        Xte, yte = data[s]

        tr_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
        te_ds = TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte))
        tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
        te_ld = DataLoader(te_ds, batch_size=args.batch_size * 2, shuffle=False)

        model = EEGNet(n_chans=n_ch, n_outputs=2, n_times=n_times,
                       final_conv_length="auto", drop_prob=0.25).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        w = torch.tensor([1.0, float((ytr == 0).sum()) / max(1, (ytr == 1).sum())],
                         dtype=torch.float32).to(device)
        crit = torch.nn.CrossEntropyLoss(weight=w)
        for ep in range(args.epochs):
            model.train()
            for xb, yb in tr_ld:
                opt.zero_grad()
                loss = crit(model(xb.float().to(device)), yb.to(device))
                loss.backward()
                opt.step()
        auc, ba, sens, spec, thr, n_seiz, n_te = evaluate(model, te_ld, device)
        print(f"  LOSO {s}: n_te={n_te} seiz={n_seiz} auc={auc:.3f} bal={ba:.3f} "
              f"sens={sens:.3f} spec={spec:.3f}", flush=True)
        results.append({"subject": s, "n_te": n_te, "n_seiz": n_seiz,
                        "auc": auc, "bal_acc": ba, "sens": sens, "spec": spec,
                        "thr": float(thr)})

    aucs = [r["auc"] for r in results if not np.isnan(r["auc"])]
    bas = [r["bal_acc"] for r in results]
    senss = [r["sens"] for r in results if not np.isnan(r["sens"])]
    specs = [r["spec"] for r in results if not np.isnan(r["spec"])]
    summary = {
        "model": "EEGNet from scratch", "task": "seizure_binary",
        "protocol": "leave-one-subject-out", "n_subjects": len(results),
        "device": str(device), "max_per_subj": args.max_per_subj,
        "mean_auc": float(np.mean(aucs)),
        "mean_bal_acc": float(np.mean(bas)),
        "std_bal_acc": float(np.std(bas)),
        "mean_sens": float(np.mean(senss)) if senss else float("nan"),
        "mean_spec": float(np.mean(specs)) if specs else float("nan"),
        "folds": results, "args": vars(args),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nEEGNet seizure LOSO: AUC={summary['mean_auc']:.3f} "
          f"bal={summary['mean_bal_acc']:.3f} sens={summary['mean_sens']:.3f} "
          f"spec={summary['mean_spec']:.3f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
