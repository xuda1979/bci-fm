"""EEGNetv4 from-scratch baseline on eegmat cognitive-load (background vs arithmetic).

Same grouped-subject CV protocol as probe_apnea.py (5 folds, subject-disjoint),
so the from-scratch CNN is directly comparable to the frozen CBraMod probe.
Reports accuracy / balanced accuracy / ROC-AUC, mirroring the probe metrics.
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


def evaluate(model, loader, device):
    """Return (acc, bal_acc, auc, y, p)."""
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            p = torch.softmax(model(xb), dim=-1)[:, 1].cpu().numpy()
            ys.append(yb.numpy())
            ps.append(p)
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    pred = (p >= 0.5).astype(int)
    acc = float((pred == y).mean())
    bals = []
    for c in (0, 1):
        m = y == c
        if m.any():
            bals.append(float((pred[m] == c).mean()))
    bal = float(np.mean(bals))
    # rank-based AUC (no sklearn dependency needed)
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos and n_neg:
        auc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    else:
        auc = float("nan")
    return acc, bal, auc, y, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="eegnet_cogload")
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--suffix", default="cogload")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"device: {device} | EEGNet from scratch on {args.suffix}", flush=True)

    files = sorted(glob.glob(os.path.join(args.processed_dir, f"*_{args.suffix}.npz")))
    subs = {}
    for f in files:
        name = os.path.basename(f).split("_")[0]
        d = np.load(f, allow_pickle=True)
        subs.setdefault(name, []).append((trim_to_patch(zscore_per_epoch(d["X"])), d["y"]))
    subj_names = sorted(subs)
    # concatenate per-subject windows
    cat = {k: (np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))
           for k, v in subs.items()}
    n_sub = len(subj_names)
    print(f"loaded {n_sub} subjects, {sum(len(cat[s][1]) for s in subj_names)} windows", flush=True)

    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n_sub)
    fold_size = max(1, n_sub // args.folds)
    folds = [perm[k * fold_size:(k + 1) * fold_size] for k in range(args.folds)]
    rest = perm[args.folds * fold_size:]
    if len(rest):
        folds[-1] = np.concatenate([folds[-1], rest])

    n_times = cat[subj_names[0]][0].shape[-1]
    n_ch = cat[subj_names[0]][0].shape[1]
    results = []
    for k, test_idx in enumerate(folds):
        test_s = [subj_names[i] for i in test_idx]
        train_s = [subj_names[i] for i in range(n_sub) if i not in test_idx]
        Xtr = np.concatenate([cat[s][0] for s in train_s])
        ytr = np.concatenate([cat[s][1] for s in train_s])
        Xte = np.concatenate([cat[s][0] for s in test_s])
        yte = np.concatenate([cat[s][1] for s in test_s])

        tr_ds = TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(ytr).long())
        te_ds = TensorDataset(torch.from_numpy(Xte).float(), torch.from_numpy(yte).long())
        tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
        te_ld = DataLoader(te_ds, batch_size=args.batch_size * 2, shuffle=False)

        model = EEGNet(n_chans=n_ch, n_outputs=2, n_times=n_times,
                       final_conv_length="auto", drop_prob=0.25).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        # mild class weighting so the baseline is not trivially biased to majority
        w = torch.tensor([1.0, float((ytr == 0).sum()) / max(1, (ytr == 1).sum())],
                         dtype=torch.float32).to(device)
        crit = torch.nn.CrossEntropyLoss(weight=w)
        for ep in range(args.epochs):
            model.train()
            for xb, yb in tr_ld:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
        acc, bal, auc, y, p = evaluate(model, te_ld, device)
        print(f"FOLD {k+1}/{len(folds)} acc={acc:.4f} bal={bal:.4f} auc={auc:.4f} "
              f"test={test_s}", flush=True)
        results.append({"fold": k + 1, "test_subjects": test_s,
                        "acc": acc, "bal_acc": bal, "auc": auc})

    summary = {
        "model": "EEGNet from scratch", "task": f"{args.suffix}_binary",
        "n_subjects": n_sub, "folds": len(results),
        "mean_acc": float(np.mean([r["acc"] for r in results])),
        "mean_bal_acc": float(np.mean([r["bal_acc"] for r in results])),
        "mean_auc": float(np.mean([r["auc"] for r in results])),
        "std_bal_acc": float(np.std([r["bal_acc"] for r in results])),
        "args": vars(args), "results": results,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nEEGNet {args.suffix}: acc {summary['mean_acc']:.3f} "
          f"bal {summary['mean_bal_acc']:.3f} auc {summary['mean_auc']:.3f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
