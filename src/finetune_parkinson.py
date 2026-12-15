"""Supervised finetune of CBraMod for Parkinson diagnosis (ds002778).

OpenNeuro ds002778: 31 subjects (15 PD / 16 HC), eyes-closed resting EEG,
30 s windows (6000 taps) → parkinson_binary.  The frozen probe
(probe_parkinson.py) is near chance (bal_acc 0.647 vs majority 0.662);
this tests the same hypothesis validated on dementia (0.516 -> 0.590):
does backbone finetune lift a heterogeneous neurodegenerative task?

Contract (identical to probe_parkinson.py for direct comparison):
  - grouped (subject-level) 5-fold CV, same fold assignment
  - 30 s / 6000-tap windows
  - metrics: plain accuracy + macro balanced accuracy + per-class recall

Training (same recipe as finetune_seizure.py):
  - class-balanced CE (sqrt inverse-frequency, clipped 0.25-4.0)
  - differential LR: backbone 0.1x, head 1x, AdamW, cosine schedule
  - early stop on a held-out 20% of train subjects (val bal_acc)
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from braindecode.models import CBraMod
from safetensors.torch import load_file

WEIGHTS = "models/model.safetensors"
RESULTS_DIR = "results"
DEFAULT_SEED = 42


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    try:
        import torch_npu  # noqa
        if torch.npu.is_available():
            return "npu"
    except Exception:
        pass
    return "cpu"


def to_dev(d, dev):
    return d.npu() if dev == "npu" else d.to(dev)


def load_backbone(n_times):
    m = CBraMod(n_chans=19, n_outputs=2, n_times=n_times)
    sd = load_file(WEIGHTS)
    m.load_state_dict(sd, strict=False)
    return m


class LazyDataset(Dataset):
    def __init__(self, Xs, ys, idxs, per_subject_cap=0, seed=DEFAULT_SEED):
        self.refs = []
        self.Xs, self.ys = Xs, ys
        rng = np.random.default_rng(seed)
        for s in idxs:
            n = len(self.ys[s])
            if per_subject_cap and n > per_subject_cap:
                keep = rng.choice(n, per_subject_cap, replace=False)
                keep.sort()
                self.refs.extend((s, int(j)) for j in keep)
            else:
                self.refs.extend((s, j) for j in range(n))

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, i):
        s, j = self.refs[i]
        x = torch.from_numpy(np.asarray(self.Xs[s][j]).astype(np.float32))
        y = torch.tensor(int(self.ys[s][j]), dtype=torch.long)
        return x, y


class FTModel(nn.Module):
    def __init__(self, n_times):
        super().__init__()
        self.backbone = load_backbone(n_times)
        self.head = nn.LazyLinear(2)

    def forward(self, x):
        feats = self.backbone(x, return_features=True)["features"]
        flat = feats.reshape(feats.shape[0], -1)
        return self.head(flat)


@torch.no_grad()
def predict_softmax(model, X, device, bs=8):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs].astype(np.float32))
        xb = to_dev(xb, device)
        out.append(torch.softmax(model(xb), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def bal_acc(y, p):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, p))


def run_fold(Xs, ys, subs, test_idx, device, epochs, lr, bs, max_per_class,
             n_folds, fold):
    tr_all = [i for i in range(len(subs)) if i not in set(test_idx)]
    n_times = Xs[0].shape[-1]

    rng = np.random.RandomState(DEFAULT_SEED + fold)
    tr_perm = list(tr_all)
    rng.shuffle(tr_perm)
    n_val = max(1, len(tr_perm) // 5)
    val_idx, fit_idx = tr_perm[:n_val], tr_perm[n_val:]

    fit_ld = DataLoader(LazyDataset(Xs, ys, fit_idx, max_per_class),
                        batch_size=bs, shuffle=True, drop_last=True)
    val_ld = DataLoader(LazyDataset(Xs, ys, val_idx), batch_size=bs)

    model = FTModel(n_times).to(device)
    bb = [p for n, p in model.named_parameters()
          if n.startswith("backbone") and p.requires_grad]
    head = [p for n, p in model.named_parameters()
            if n.startswith("head") and p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": bb, "lr": lr * 0.1},
         {"params": head, "lr": lr}],
        weight_decay=0.01)
    fit_counts = np.bincount(np.concatenate([ys[i] for i in fit_idx]),
                             minlength=2).astype(np.float64)
    fit_counts = np.maximum(fit_counts, 1.0)
    w = (fit_counts.sum() / (2 * fit_counts)) ** 0.5
    w = np.clip(w, 0.25, 4.0)
    crit = nn.CrossEntropyLoss(
        weight=torch.tensor(w, dtype=torch.float32, device=device))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.time()
    best_state, best_val = None, -1.0
    for ep in range(1, epochs + 1):
        model.train()
        tot = n = 0
        for xb, yb in fit_ld:
            xb, yb = to_dev(xb, device), to_dev(yb, device)
            logits = model(xb)
            loss = crit(logits, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * yb.numel()
            n += yb.numel()
        vp = np.concatenate([predict_softmax(model, Xs[s], device, bs)
                             for s in val_idx])
        vy = np.concatenate([ys[s] for s in val_idx])
        vbest = max(bal_acc(vy, (vp >= t).astype(int))
                    for t in np.linspace(0.05, 0.95, 19))
        sched.step()
        if vbest > best_val:
            best_val = vbest
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs:
            print(f"    fold{fold} ep{ep} loss={tot/max(n,1):.3f} "
                  f"val_bal={vbest:.3f} best={best_val:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    model.load_state_dict(best_state)

    te_pp = np.concatenate([predict_softmax(model, Xs[s], device, bs)
                            for s in test_idx])
    te_yy = np.concatenate([ys[s] for s in test_idx])
    pred = (te_pp >= 0.5).astype(int)
    acc = float((pred == te_yy).mean())
    te_subs = [subs[s] for s in test_idx]
    labels = ["control", "parkinson"]
    per_class = {}
    for c in range(2):
        mask = te_yy == c
        if mask.sum() > 0:
            per_class[labels[c]] = round(float((pred[mask] == c).mean()), 3)
    ba = bal_acc(te_yy, pred)
    print(f"  fold{fold}: acc={acc:.3f} bal_acc={ba:.3f} "
          f"n_te_subj={len(te_subs)} per_class={per_class} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return {"fold": fold, "test_subjects": te_subs, "acc": acc,
            "bal_acc": ba, "per_class": per_class, "val_bal": float(best_val),
            "elapsed": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-per-class", type=int, default=400)
    ap.add_argument("--tag", default="parkinson_ft")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = pick_device()
    print(f"device={device}", flush=True)
    torch.manual_seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)

    files = sorted(glob.glob(os.path.join(args.processed_dir, "*_parkinson.npz")))
    if not files:
        raise SystemExit("no *_parkinson.npz found")
    Xs, ys, subs, groups = [], [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        Xs.append(d["X"].astype(np.float16))
        ys.append(d["y"].astype(np.int64))
        subs.append(meta["subject"])
        groups.append(meta.get("group", ""))
        d.close()
    print(f"{len(files)} subjects loaded "
          f"({sum(x.nbytes for x in Xs) / 2**20:.0f}MiB fp16)", flush=True)

    uniq = sorted(set(subs))
    test_folds = [set(uniq[k::args.folds]) for k in range(args.folds)]
    labels_key = json.load(open(files[0][:-4] + ".json"))["labels"]
    print(f"labels={labels_key}, grouped {args.folds}-fold over "
          f"{len(uniq)} subjects", flush=True)

    rows = []
    for k in range(args.folds):
        test_idx = [i for i, s in enumerate(subs) if s in test_folds[k]]
        rows.append(run_fold(Xs, ys, subs, test_idx, device, args.epochs,
                             args.lr, args.batch_size, args.max_per_class,
                             args.folds, k))

    accs = [r["acc"] for r in rows]
    bas = [r["bal_acc"] for r in rows]
    summary = {"task": "parkinson_binary", "mode": "supervised_finetune",
               "labels": labels_key, "protocol": "grouped-5-fold",
               "n_subjects": len(uniq), "backbone_lr_scale": 0.1,
               "epochs": args.epochs, "max_per_class_train": args.max_per_class,
               "folds": rows, "device": device,
               "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs)),
               "mean_bal_acc": float(np.mean(bas)),
               "std_bal_acc": float(np.std(bas)),
               "majority_baseline": 0.662,
               "args": vars(args)}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nparkinson finetune grouped-5-fold: acc={np.mean(accs):.3f} "
          f"+/- {np.std(accs):.3f} bal_acc={np.mean(bas):.3f} "
          f"+/- {np.std(bas):.3f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
