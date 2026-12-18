"""Supervised CBraMod finetune on UCI EEG alcohol (2-class, 122 subjects).

Same subject-disjoint 5-fold protocol as probe_uci_eeg.py / baseline_eegnet_uci.py.
Follows finetune_v2.py training core exactly (AdamW body/head split, cosine
scheduler, early stop) so the result is directly comparable.

Usage:
  python3 src/finetune_uci_eeg.py --folds 5 --epochs 20
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from braindecode.models import CBraMod
from safetensors.torch import load_file

WEIGHTS = "models/model.safetensors"
RESULTS_DIR = "results"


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
                    input_window_seconds=4.0)
    sd = load_file(WEIGHTS)
    model_sd = model.state_dict()
    matched = {k: v for k, v in sd.items()
               if k in model_sd and model_sd[k].shape == v.shape}
    model_sd.update(matched)
    model.load_state_dict(model_sd)
    model.to(dev)
    print(f"  loaded {len(matched)}/{len(model_sd)} pretrained tensors")
    return model


def make_loaders(trX, trY, vaX, vaY, bs):
    tr = TensorDataset(torch.from_numpy(trX), torch.from_numpy(trY).long())
    va = TensorDataset(torch.from_numpy(vaX), torch.from_numpy(vaY).long())
    return (DataLoader(tr, batch_size=bs, shuffle=True),
            DataLoader(va, batch_size=bs * 2, shuffle=False))


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(dev), yb.to(dev)
        pred = model(xb).argmax(dim=-1)
        correct += (pred == yb).sum().item()
        total += yb.numel()
    return correct / max(total, 1)


def train_one_fold(model, tr_ld, va_ld, dev, epochs, lr):
    head_params = [p for n, p in model.named_parameters() if "final_layer" in n]
    body_params = [p for n, p in model.named_parameters() if "final_layer" not in n]
    opt = torch.optim.AdamW([
        {"params": body_params, "lr": lr * 0.1},
        {"params": head_params, "lr": lr},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc, best_state, patience, bad = 0.0, None, 10, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = n = 0
        for xb, yb in tr_ld:
            xb, yb = xb.to(dev), yb.to(dev)
            logits = model(xb)
            loss = criterion(logits, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * yb.numel()
            n += yb.numel()
        sched.step()
        val_acc = evaluate(model, va_ld, dev)
        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            marker = " *"
        else:
            bad += 1
        if ep % 5 == 0 or ep == 1:
            print(f"    ep{ep:03d} loss={tot_loss/max(n,1):.4f} val_acc={val_acc:.4f}{marker} [{time.time()-t0:.0f}s]", flush=True)
        if bad >= patience:
            print(f"    early stop at ep{ep}", flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--tag", default="uci_eeg_finetune")
    ap.add_argument("--processed", default="data/processed_unified/122_uci_eeg.npz")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    dev = device()
    print(f"device={dev} folds={args.folds} epochs={args.epochs}", flush=True)

    d = np.load(args.processed, allow_pickle=True)
    X = d["x"].astype(np.float32)
    y = d["y"].astype(np.int64)
    groups = np.asarray([str(g) for g in d["groups"]])
    del d
    uniq = sorted(set(groups))
    print(f"X{X.shape} y0={np.bincount(y).tolist()} subjects={len(uniq)}", flush=True)

    accs = []
    for fold in range(args.folds):
        te_subj = set(uniq[fold::args.folds])
        tr = [i for i, s in enumerate(groups) if s not in te_subj]
        te = [i for i, s in enumerate(groups) if s in te_subj]
        trX, trY = X[tr], y[tr]
        vaX, vaY = X[te], y[te]
        model = build_model(dev, n_outputs=2)
        tr_ld, va_ld = make_loaders(trX, trY, vaX, vaY, args.bs)
        acc = train_one_fold(model, tr_ld, va_ld, dev, args.epochs, args.lr)
        print(f"  fold{fold}: acc={acc:.4f}", flush=True)
        accs.append(acc)

    summary = {"task": "uci_eeg_alcohol", "probe": "finetune", "n_subjects": len(uniq),
               "n_trials": int(len(y)), "device": dev, "epochs": args.epochs,
               "folds": [round(a, 4) for a in accs],
               "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs))}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nCBraMod finetune UCI: {np.mean(accs):.3f} +/- {np.std(accs):.3f} -> {out}")


if __name__ == "__main__":
    main()
