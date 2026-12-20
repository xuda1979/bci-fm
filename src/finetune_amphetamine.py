"""Supervised CBraMod finetune on amphetamine dose resting EEG (ds003987), placebo vs 10mg vs 20mg.

Same subject-disjoint 5-fold protocol as probe_cln3.py / baseline_eegnet_amphetamine.py:
frozen-feature linear probe, EEGNet from scratch, and CBraMod finetune all report
accuracy AND balanced accuracy over the same folds, so the 3 methods are directly
comparable (honest same-protocol benchmark).

Loads amphetamine.npz (float16, 1-s windows) as a memory map and serves trains batches
through a lazy index dataset — no full-matrix train/val copies (2 GB float32 would
exceed comfortable host memory). Per-epoch training steps are capped so a 20-epoch
run fits a reasonable wall-clock budget.

Usage:
  python3 src/finetune_cln3.py --folds 5 --epochs 20 --max-steps 400
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from braindecode.models import CBraMod
from safetensors.torch import load_file

WEIGHTS = "models/model.safetensors"
RESULTS_DIR = "results"
NPZ = "data/processed_unified/amphetamine.npz"
LABELS = ["Placebo", "10mg", "20mg"]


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


def build_model(dev, n_outputs=2):
    model = CBraMod(n_chans=19, n_outputs=n_outputs, sfreq=200,
                    input_window_seconds=1.0)
    sd = load_file(WEIGHTS)
    model_sd = model.state_dict()
    matched = {k: v for k, v in sd.items()
               if k in model_sd and model_sd[k].shape == v.shape}
    model_sd.update(matched)
    model.load_state_dict(model_sd)
    model.to(dev)
    print(f"  loaded {len(matched)}/{len(model_sd)} pretrained tensors", flush=True)
    return model


class IdxDS(Dataset):
    """Lazy window-indexed dataset over a float16 on-disk array (no copies)."""

    def __init__(self, X, y, idx):
        self.X = X
        self.y = y.astype(np.int64)
        self.idx = idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return np.asarray(self.X[j]).astype(np.float32), self.y[j]


def make_loaders(X, y, tr_idx, va_idx, bs):
    tr = IdxDS(X, y, tr_idx)
    va = IdxDS(X, y, va_idx)
    return (DataLoader(tr, batch_size=bs, shuffle=True),
            DataLoader(va, batch_size=bs * 2, shuffle=False))


@torch.no_grad()
def evaluate(model, loader, dev, n_cls):
    model.eval()
    preds, ys = [], []
    for xb, yb in loader:
        xb = xb.to(dev)
        pred = model(xb).argmax(dim=-1).cpu().numpy()
        preds.append(pred)
        ys.append(yb.numpy())
    pred = np.concatenate(preds)
    y = np.concatenate(ys)
    acc = float((pred == y).mean())
    bals = [float((pred[y == c] == c).mean()) for c in range(n_cls) if (y == c).sum() > 0]
    return acc, float(np.mean(bals))


def train_one_fold(model, tr_ld, va_ld, dev, epochs, lr, max_steps, n_cls):
    head_params = [p for n, p in model.named_parameters() if "final_layer" in n]
    body_params = [p for n, p in model.named_parameters() if "final_layer" not in n]
    opt = torch.optim.AdamW([
        {"params": body_params, "lr": lr * 0.1},
        {"params": head_params, "lr": lr},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    best_bal, best_state, patience, bad = 0.0, None, 10, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = n = steps = 0
        it = iter(tr_ld)
        for xb, yb in it:
            xb, yb = xb.to(dev), yb.to(dev)
            logits = model(xb)
            loss = criterion(logits, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * yb.numel()
            n += yb.numel()
            steps += 1
            if max_steps and steps >= max_steps:
                break
        sched.step()
        val_acc, val_bal = evaluate(model, va_ld, dev, n_cls)
        marker = ""
        if val_bal > best_bal:
            best_bal = val_bal
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            marker = " *"
        else:
            bad += 1
        if ep % 3 == 0 or ep == 1:
            print(f"    ep{ep:03d} loss={tot_loss/max(n,1):.4f} n={n} "
                  f"val_acc={val_acc:.4f} val_bal={val_bal:.4f}{marker} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        if bad >= patience:
            print(f"    early stop at ep{ep}", flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return evaluate(model, va_ld, dev, n_cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--tag", default="amphetamine_finetune")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    dev = device()
    print(f"device={dev} folds={args.folds} epochs={args.epochs} "
          f"max_steps={args.max_steps}", flush=True)

    d = np.load(NPZ, mmap_mode="r", allow_pickle=True)
    X = d["x"]                       # float16 memmap, keep on disk
    y = np.asarray(d["y"]).astype(np.int64)
    groups = np.asarray([str(g) for g in d["groups"]])
    uniq = sorted(set(groups.tolist()))
    print(f"X{X.shape} y0={np.bincount(y).tolist()} subjects={len(uniq)}", flush=True)

    accs, bals = [], []
    for fold in range(args.folds):
        te_subj = set(uniq[fold::args.folds])
        tr = [i for i, s in enumerate(groups) if s not in te_subj]
        te = [i for i, s in enumerate(groups) if s in te_subj]
        model = build_model(dev, n_outputs=len(LABELS))
        tr_ld, va_ld = make_loaders(X, y, tr, te, args.bs)
        acc, bal = train_one_fold(model, tr_ld, va_ld, dev, args.epochs, args.lr,
                                  args.max_steps, len(LABELS))
        print(f"  fold{fold}: acc={acc:.4f} bal={bal:.4f}", flush=True)
        accs.append(acc)
        bals.append(bal)

    summary = {"task": "amphetamine_dose", "probe": "finetune", "labels": LABELS,
               "n_subjects": len(uniq), "n_trials": int(len(y)), "device": dev,
               "epochs": args.epochs,
               "folds": [[round(a, 4), round(b, 4)] for a, b in zip(accs, bals)],
               "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
               "mean_bal_acc": float(np.mean(bals)), "std_bal_acc": float(np.std(bals))}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nCBraMod finetune amphetamine: acc {np.mean(accs):.3f} +/- {np.std(accs):.3f} "
          f"| bal {np.mean(bals):.3f} +/- {np.std(bals):.3f} -> {out}")


if __name__ == "__main__":
    main()
