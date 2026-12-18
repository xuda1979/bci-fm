"""EEGNetv4 from-scratch baseline on Sleep-EDF 5-class staging.

Same subject-disjoint split as src/probe_sleep.py (uniq[fold::folds]) so the
from-scratch CNN is directly comparable to the frozen CBraMod probe
(results/sleep_probe_sc16.json: 16 SC night subjects, 0.844 +/- 0.037).

Memory-bounded: all retained windows are written once to a float16 memmap on
disk; training/fold assembly indexes the memmap (OS page cache), so RAM stays
far below the full corpus. Optional --max-per-subj caps windows class-
proportionally; default 0 = keep all (matches the probe, which used all).
"""
import argparse
import glob
import json
import os
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from braindecode.models import EEGNet

from baseline_eegnet import zscore_per_epoch, trim_to_patch

RESULTS_DIR = "results"


def cap_proportional(y, cap, rng, n_cls=5):
    if cap <= 0 or len(y) <= cap:
        return np.arange(len(y))
    keep = []
    for c in range(n_cls):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        n_c = max(1, min(int(round(cap * len(idx) / len(y))), len(idx)))
        keep.append(rng.choice(idx, n_c, replace=False))
    return np.sort(np.concatenate(keep))


class MemmapDS(Dataset):
    def __init__(self, X, y, idx):
        self.X, self.y, self.idx = X, y, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return torch.from_numpy(np.asarray(self.X[j], dtype=np.float32)), int(self.y[j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--prefix", default="SC", help="subject prefix filter (SC=night, ST=day, ''=all)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-per-subj", type=int, default=0, help="0 = keep all windows")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="eegnet_sleep")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={dev}", flush=True)

    files = sorted(glob.glob(os.path.join(args.processed_dir, "*_sleep.npz")))
    files = [f for f in files if os.path.basename(f).startswith(args.prefix)]
    if not files:
        raise SystemExit(f"no *{args.prefix}*_sleep.npz found")

    # ---- pass 1: count retained windows, learn shapes/labels ----
    labels = None
    n_ch = n_times = None
    per_sub = []  # (subject, y_retained, offset)
    total = 0
    plan = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        labels = meta["labels"]
        X = d["X"]; y = d["y"].astype(np.int64)
        n_ch, n_times = X.shape[1], X.shape[2]
        del d
        idx = cap_proportional(y, args.max_per_subj, rng, n_cls=len(labels))
        idx = idx[::1]
        n_times_t = (n_times // 200) * 200
        plan.append((f, meta["subject"], idx, y[idx], n_times_t))
        per_sub.append([meta["subject"], None, total])
        total += len(idx)
    n_times = plan[0][4]
    print(f"{len(plan)} subjects, {total} windows, n_ch={n_ch} n_times={n_times} n_cls={len(labels)}", flush=True)

    # ---- pass 2: write float16 memmap ----
    cache_dir = args.cache_dir or tempfile.mkdtemp(prefix="sleep_mm_")
    os.makedirs(cache_dir, exist_ok=True)
    Xmm_path = os.path.join(cache_dir, "X.f16.npy")
    Xmm = np.lib.format.open_memmap(Xmm_path, mode="w+", dtype=np.float16,
                                    shape=(total, n_ch, n_times))
    Yall = np.zeros(total, dtype=np.int64)
    subs = []
    off = 0
    for f, subj, idx, ysel, nt in plan:
        d = np.load(f, allow_pickle=True)
        X = d["X"].astype(np.float32)
        del d
        Xsel = X[idx][..., :nt]
        del X
        Xsel = trim_to_patch(zscore_per_epoch(Xsel), 200).astype(np.float16)
        Xmm[off:off + len(idx)] = Xsel
        Yall[off:off + len(idx)] = ysel
        subs += [subj] * len(idx)
        off += len(idx)
        print(f"   wrote {subj}: {len(idx)} win {np.bincount(ysel,minlength=len(labels)).tolist()}", flush=True)
        del Xsel
    Xmm.flush(); del Xmm
    Xmm = np.load(Xmm_path, mmap_mode="r")
    subs = np.array(subs)

    uniq = sorted(set(subs.tolist()))
    n_cls = len(labels)
    print(f"memmap {Xmm_path} {Xmm.shape} ({Xmm.nbytes/1e9:.2f} GB on disk)", flush=True)

    fold_res = []
    for fold in range(args.folds):
        test_s = set(uniq[fold::args.folds])
        te_idx = np.where(np.isin(subs, list(test_s)))[0]
        tr_idx = np.where(~np.isin(subs, list(test_s)))[0]

        tr_ld = DataLoader(MemmapDS(Xmm, Yall, tr_idx), batch_size=args.batch_size,
                           shuffle=True, num_workers=0)
        te_ld = DataLoader(MemmapDS(Xmm, Yall, te_idx), batch_size=args.batch_size * 2,
                           shuffle=False, num_workers=0)

        model = EEGNet(n_chans=n_ch, n_outputs=n_cls, n_times=n_times,
                       final_conv_length="auto", drop_prob=0.25).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        crit = torch.nn.CrossEntropyLoss()
        for ep in range(args.epochs):
            model.train()
            for xb, yb in tr_ld:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()

        model.eval()
        preds_all, ys_all = [], []
        with torch.no_grad():
            for xb, yb in te_ld:
                pred = model(xb.to(dev)).argmax(-1).cpu().numpy()
                preds_all.append(pred); ys_all.append(yb.numpy())
        pred_c = np.concatenate(preds_all); y_c = np.concatenate(ys_all)
        acc = float((pred_c == y_c).mean())
        bals = [float((pred_c[y_c == c] == c).mean()) for c in range(n_cls) if (y_c == c).sum() > 0]
        bal = float(np.mean(bals))
        pca = {labels[c]: round(float((pred_c[y_c == c] == c).mean()), 3)
               for c in range(n_cls) if (y_c == c).sum() > 0}
        print(f"  fold{fold}: acc={acc:.3f} bal={bal:.3f} n_te={len(y_c)} per_class={pca}", flush=True)
        fold_res.append([fold, acc, bal, pca])

    accs = [r[1] for r in fold_res]
    bals = [r[2] for r in fold_res]
    summary = {"task": "sleep_stage5", "model": "EEGNet from scratch",
               "protocol": f"grouped {args.folds}-fold, subject disjoint (prefix={args.prefix})",
               "labels": labels, "n_subjects": len(uniq), "n_windows": int(total),
               "device": str(dev), "epochs": args.epochs, "max_per_subj": args.max_per_subj,
               "folds": fold_res,
               "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
               "mean_bal_acc": float(np.mean(bals)), "std_bal_acc": float(np.std(bals))}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nEEGNet sleep {args.prefix or 'all'} ({len(uniq)} subj, {total} win): "
          f"acc {np.mean(accs):.3f} +/- {np.std(accs):.3f} | bal {np.mean(bals):.3f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
