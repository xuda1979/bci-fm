"""Multi-dataset / multi-task finetuning of CBraMod (memory-safe).

One shared CBraMod backbone; each (dataset, task) gets its own linear head on
top of pooled backbone features.  Evaluated under leave-subjects-out CV.

Memory: per-subject arrays are kept as float16 and converted to float32 one
sample at a time by a lazy Dataset, so the working set stays far below the
host budget even for many subjects.  (Concatenating all 30 s windows would
need ~1 GB/subject.)

Datasets consumed from data/processed_unified/*.npz (preprocess_unified.py):
    sleep_stage5   (Wake/N1/N2/N3/REM, 5-class)
    seizure_binary (CHB-MIT background/seizure, 2-class)
    dementia3      (ds004504 control/Alzheimer's/FTD, 3-class)

Usage:
  python3 src/multitask_train.py --task sleep_stage5 --folds 5 --epochs 25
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
    # final_layer mismatch expected: we use return_features + our own head
    m.load_state_dict(sd, strict=False)
    return m


class LazyDataset(Dataset):
    """Index across a list of per-subject (X float16, y) arrays lazily."""

    def __init__(self, Xs, ys, idxs):
        # flatten (subject_idx, local_idx) pairs for the selected subjects
        self.refs = []
        self.Xs, self.ys = Xs, ys
        for s in idxs:
            n = len(self.ys[s])
            self.refs.extend((s, j) for j in range(n))

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, i):
        s, j = self.refs[i]
        x = torch.from_numpy(self.Xs[s][j].astype(np.float32))
        y = torch.tensor(int(self.ys[s][j]), dtype=torch.long)
        return x, y


class MultiTaskModel(nn.Module):
    def __init__(self, n_times):
        super().__init__()
        self.backbone = load_backbone(n_times)
        self.heads = nn.ModuleDict()

    def head_for(self, feat_dim, n_cls, device):
        key = f"h{n_cls}_{feat_dim}"
        if key not in self.heads:
            self.heads[key] = nn.Linear(feat_dim, n_cls).to(device)
        return self.heads[key]

    def forward(self, x, n_cls, device):
        feats = self.backbone(x, return_features=True)["features"]
        flat = feats.reshape(feats.shape[0], -1)
        return self.head_for(flat.shape[1], n_cls, device)(flat)


TASK_PAT = {
    "sleep_stage5": "_sleep",     # Sleep-EDF 5-class
    "seizure_binary": "_seizure",  # CHB-MIT binary
    "dementia3": "_ad",            # OpenNeuro ds004504 3-class
}

def load_task(processed_dir, task, limit=None):
    pat = TASK_PAT[task]
    files = sorted(glob.glob(os.path.join(processed_dir, f"*{pat}.npz")))
    if limit:
        files = files[:limit]
    Xs, ys, subs, meta = [], [], [], None
    for f in files:
        base = f[:-4]                          # strip .npz
        xnp, ynp, jp = base + ".X.npy", base + ".y.npy", base + ".json"
        if os.path.exists(xnp) and os.path.exists(ynp):
            # memory-mapped float16 -> only touched windows are paged in
            Xs.append(np.load(xnp, mmap_mode="r"))
            ys.append(np.load(ynp))
            meta = json.load(open(jp))
        else:
            d = np.load(f)
            Xs.append(d["X"])
            ys.append(d["y"].astype(np.int64))
            meta = json.loads(str(d["meta"]))
        subs.append(meta["subject"])
    return Xs, ys, subs, meta


def split_by_subject(subs, fold, n_folds):
    uniq = sorted(set(subs))
    test = set(uniq[fold::n_folds])
    tr = [i for i, s in enumerate(subs) if s not in test]
    te = [i for i, s in enumerate(subs) if s in test]
    return tr, te


@torch.no_grad()
def evaluate(model, ld, n_cls, device):
    model.eval()
    correct = total = 0
    per_cls = {}
    for xb, yb in ld:
        xb, yb = to_dev(xb, device), to_dev(yb, device)
        pred = model(xb, n_cls, device).argmax(-1)
        correct += (pred == yb).sum().item()
        total += yb.numel()
        for c in yb.unique().tolist():
            m = yb == c
            per_cls[c] = per_cls.get(c, [0, 0])
            per_cls[c][0] += (pred[m] == c).sum().item()
            per_cls[c][1] += m.sum().item()
    acc = correct / max(total, 1)
    pca = {c: v[0] / max(v[1], 1) for c, v in per_cls.items()}
    return acc, pca


@torch.no_grad()
def evaluate_subjects(model, Xs, ys, idxs, n_cls, device, bs=8):
    """Subject-level evaluation: majority-vote predictions across windows.

    Diagnosis datasets (dementia) label every window of a subject with the
    same diagnosis, so window-level accuracy over-represents subjects with
    more windows.  Report macro-recall over subjects (the honest target).
    """
    model.eval()
    votes, trues = {}, {}
    for s in idxs:
        X = Xs[s]
        preds = []
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs].astype(np.float32))
            xb = to_dev(xb, device)
            preds.append(model(xb, n_cls, device).argmax(-1).cpu().numpy())
        votes[s] = np.bincount(np.concatenate(preds), minlength=n_cls).argmax()
        trues[s] = int(ys[s][0])
    pred = np.array([votes[s] for s in idxs], dtype=np.int64)
    y = np.array([trues[s] for s in idxs], dtype=np.int64)
    acc = float((pred == y).mean())
    # classes present in this split; pca is keyed by the real class id
    present = [c for c in range(n_cls) if (y == c).sum() > 0]
    rec = [float((pred[y == c] == c).mean()) for c in present]
    bal_acc = float(np.mean(rec)) if rec else 0.0
    pca = {c: rec[i] for i, c in enumerate(present)}
    return acc, bal_acc, pca


def run_fold(Xs, ys, subs, fold, n_folds, n_cls, device, epochs, lr, bs):
    tr_idx, te_idx = split_by_subject(subs, fold, n_folds)
    n_times = Xs[0].shape[-1]
    tr_ld = DataLoader(LazyDataset(Xs, ys, tr_idx), batch_size=bs, shuffle=True, drop_last=True)
    te_ld = DataLoader(LazyDataset(Xs, ys, te_idx), batch_size=bs)

    model = MultiTaskModel(n_times).to(device)
    # differential LR: pretrained backbone slow, fresh head fast
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone")]
    # head is created lazily on first forward; pass head params via param group add
    opt = torch.optim.AdamW([{"params": bb, "lr": lr * 0.1}], weight_decay=0.01)
    # class-balanced loss: mitigates subject/class imbalance (e.g. dementia);
    # floor counts so a class absent from the train split cannot explode the weight
    tr_counts = np.bincount(np.concatenate([ys[i] for i in tr_idx]),
                            minlength=n_cls).astype(np.float64)
    tr_counts = np.maximum(tr_counts, 1.0)
    w = (tr_counts.sum() / (n_cls * tr_counts)) ** 0.5
    w = np.clip(w, 0.25, 4.0)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1,
                               weight=torch.tensor(w, dtype=torch.float32, device=device))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.time()
    best = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        tot = n = 0
        for xb, yb in tr_ld:
            xb, yb = to_dev(xb, device), to_dev(yb, device)
            logits = model(xb, n_cls, device)
            if ep == 1 and not getattr(model, "_head_added", False):
                hp = list(model.heads.parameters())
                opt.add_param_group({"params": hp, "lr": lr})
                model._head_added = True
            loss = crit(logits, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * yb.numel()
            n += yb.numel()
        acc, _ = evaluate(model, te_ld, n_cls, device)
        best = max(best, acc)
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            print(f"    fold{fold} ep{ep} loss={tot/max(n,1):.3f} test={acc:.3f} best={best:.3f}", flush=True)

    # subject-level metrics (majority vote) reported alongside window acc
    sbj_acc, sbj_bal, sbj_pca = evaluate_subjects(model, Xs, ys, te_idx,
                                                  n_cls, device)
    final, pca = evaluate(model, te_ld, n_cls, device)
    return {"fold": fold, "test_acc": final, "best_acc": best,
            "per_class_acc": {str(k): round(v, 3) for k, v in pca.items()},
            "subj_acc": sbj_acc, "subj_bal_acc": sbj_bal,
            "subj_per_class": {str(k): round(v, 3) for k, v in sbj_pca.items()},
            "n_test": len(te_ld.dataset), "elapsed": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sleep_stage5")
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--fold-only", type=int, default=None)
    ap.add_argument("--max-train-per-class", type=int, default=0,
                    help="optional balanced cap of training windows per class")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = pick_device()
    print(f"device={device}", flush=True)

    Xs, ys, subs, meta = load_task(args.processed_dir, args.task, args.limit)
    if len(subs) == 0:
        raise SystemExit(f"no {args.task} files in {args.processed_dir}")
    n_cls = len(meta["labels"])
    print(f"{len(subs)} subjects, labels={meta['labels']}, n_times={Xs[0].shape[-1]}", flush=True)

    folds = [args.fold_only] if args.fold_only is not None else list(range(args.folds))
    results = []
    for f in folds:
        r = run_fold(Xs, ys, subs, f, args.folds, n_cls, device, args.epochs, args.lr, args.batch_size)
        results.append(r)
        print(f"  FOLD {f}: acc={r['test_acc']:.3f} ({r['elapsed']}s)", flush=True)

    accs = [r["test_acc"] for r in results]
    summary = {"task": args.task, "labels": meta["labels"], "n_subjects": len(subs),
               "device": device, "n_times": int(Xs[0].shape[-1]), "folds": results,
               "mean_acc": float(np.mean(accs)), "std_acc": float(np.std(accs))}
    tag = args.tag or args.task
    out = os.path.join(RESULTS_DIR, f"multitask_{tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\n{args.task}: mean={np.mean(accs):.3f} +/- {np.std(accs):.3f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
