"""Supervised finetune of CBraMod for seizure detection (LOSO).

The frozen-probe protocol (probe_seizure.py) reports AUC ~0.73-0.75 in-domain
(CHB-MIT 12-subject LOSO 0.749, Siena 7-subject 0.735) but cross-dataset
transfer drops to ~0.55-0.60.  For the dementia task, supervised finetune of
the backbone lifted subject-balanced accuracy 0.516 -> 0.590; this script
tests the same hypothesis on seizure: does backbone adaptation beat the
frozen probe on the same LOSO contract?

Contract (identical to probe_seizure.py so results are directly comparable):
  - leave-one-subject-out
  - 4 s / 800-tap windows (CHB + Siena npz from preprocess_unified.py)
  - class-balanced metrics: AUC, balanced accuracy, sensitivity, specificity
  - operating threshold searched over TRAIN subjects for best balanced acc

Training:
  - class-balanced loss (sqrt inverse-frequency, clipped)
  - differential LR: backbone 0.1x, head 1x
  - cosine LR schedule, early stop on a held-out 20% of train subjects
  - per-subject training cap (--max-per-class) to bound runtime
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
    """Per-subject (X float16, y), index flattened across chosen subjects.

    X arrays are mmap'd float16 .npy sidecars; only touched windows are
    paged in, keeping RSS far below the compressed npz total (2.7 GB).
    """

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
def predict_softmax(model, X, device, bs=16):
    """Softmax class-1 probability for every window of a subject array."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs].astype(np.float32))
        xb = to_dev(xb, device)
        out.append(torch.softmax(model(xb), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def run_fold(Xs, ys, subs, test_sub, device, epochs, lr, bs, max_per_class):
    tr_idx = [i for i, s in enumerate(subs) if s != test_sub]
    n_times = Xs[0].shape[-1]

    # hold out 20% of train subjects for early stopping
    rng = np.random.RandomState(DEFAULT_SEED + len(tr_idx))
    tr_perm = list(tr_idx)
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
    # class-balanced loss (sqrt inverse-frequency, clipped) — same as
    # multitask_train.py; seizure positives are ~1-10% of windows
    fit_counts = np.bincount(np.concatenate([ys[i] for i in fit_idx]),
                             minlength=2).astype(np.float64)
    fit_counts = np.maximum(fit_counts, 1.0)
    w = (fit_counts.sum() / (2 * fit_counts)) ** 0.5
    w = np.clip(w, 0.25, 4.0)
    crit = nn.CrossEntropyLoss(
        weight=torch.tensor(w, dtype=torch.float32, device=device))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.time()
    best_state = None
    best_val = -1.0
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
        # early-stop metric: balanced acc of train threshold on validation
        vp = preds_current(model, Xs, ys, val_idx, device, bs)
        vbest, vthr = -1.0, 0.5
        for t in np.linspace(0.05, 0.95, 19):
            b = bal_acc_running(ys, val_idx, vp, t)
            if b > vbest:
                vbest, vthr = b, t
        sched.step()
        if vbest > best_val:
            best_val, best_state = vbest, {k: v.detach().cpu().clone()
                                           for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs:
            print(f"    {test_sub} ep{ep} loss={tot/max(n,1):.3f} "
                  f"val_bal={vbest:.3f} best={best_val:.3f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    model.load_state_dict(best_state)

    # ---- test metrics on held-out subject, threshold from TRAIN (fit+val) ----
    tr_pp = np.concatenate([predict_softmax(model, Xs[i], device, bs)
                            for i in tr_idx])
    tr_yy = np.concatenate([ys[i] for i in tr_idx])
    best, thr = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 19):
        b = balanced_accuracy(tr_yy, (tr_pp >= t).astype(int))
        if b > best:
            best, thr = b, t
    te_i = subs.index(test_sub)
    te_pp = predict_softmax(model, Xs[te_i], device)
    te_yy = ys[te_i]
    pred = (te_pp >= thr).astype(int)
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
    auc = float(roc_auc_score(te_yy, te_pp)) if te_yy.sum() and te_yy.sum() != len(te_yy) \
        else float("nan")
    ba = float(balanced_accuracy_score(te_yy, pred))
    cm = confusion_matrix(te_yy, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    print(f"  LOSO {test_sub}: n_te={len(te_yy)} seiz={int(te_yy.sum())} "
          f"auc={auc:.3f} bal={ba:.3f} sens={sens:.3f} spec={spec:.3f} "
          f"thr={thr:.2f} ({time.time()-t0:.0f}s)", flush=True)
    return {"subject": test_sub, "auc": auc, "bal_acc": ba, "sens": sens,
            "spec": spec, "thr": float(thr), "val_bal": float(best_val),
            "elapsed": round(time.time() - t0, 1)}


@torch.no_grad()
def preds_current(model, Xs, ys, idxs, device, bs):
    model.eval()
    out = []
    for s in idxs:
        out.append(predict_softmax(model, Xs[s], device, bs))
    return np.concatenate(out)


def bal_acc_running(ys, idxs, probs, thr):
    y = np.concatenate([ys[i] for i in idxs])
    p = (probs >= thr).astype(int)
    return balanced_accuracy(y, p)


def balanced_accuracy(y, p):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed_unified")
    ap.add_argument("--suffix", default="*_seizure.npz")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-per-class", type=int, default=600,
                    help="per-subject training cap per fold (0 = no cap)")
    ap.add_argument("--test-subjects", default="",
                    help="comma-separated subject ids to leave out (default: all)")
    ap.add_argument("--tag", default="seizure_ft")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = pick_device()
    print(f"device={device}", flush=True)
    torch.manual_seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)

    files = sorted(glob.glob(os.path.join(args.processed_dir, args.suffix)))
    if not files:
        raise SystemExit(f"no {args.suffix} in {args.processed_dir}")
    # meta pass, then lazy subject registry (X/y touched per MyDataset call)
    meta0 = None
    for f in files:
        d = np.load(f, allow_pickle=True)
        if meta0 is None:
            meta0 = json.loads(str(d["meta"]))
        d.close()
    labels = meta0["labels"]
    # 19 npz float16 total ~2.5GB; load all into memory (16Gi unified budget OK)
    Xs, ys, subs = [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        Xs.append(d["X"].astype(np.float16))
        ys.append(d["y"].astype(np.int64))
        subs.append(json.loads(str(d["meta"]))["subject"])
        d.close()
    print(f"{len(files)} subjects loaded "
          f"({sum(x.nbytes for x in Xs) / 2**30:.2f}GiB fp16)", flush=True)
    only = {s.strip() for s in args.test_subjects.split(",") if s.strip()}
    test_subs = [s for s in sorted(set(subs)) if not only or s in only]
    print(f"{len(subs)} files, LOSO over {len(test_subs)} subjects, "
          f"labels={labels}", flush=True)

    rows = []
    for ts in test_subs:
        rows.append(run_fold(Xs, ys, subs, ts, device, args.epochs,
                             args.lr, args.batch_size, args.max_per_class))

    aucs = [r["auc"] for r in rows if not np.isnan(r["auc"])]
    bas = [r["bal_acc"] for r in rows]
    senss = [r["sens"] for r in rows if not np.isnan(r["sens"])]
    specs = [r["spec"] for r in rows if not np.isnan(r["spec"])]
    summary = {"task": "seizure_binary", "mode": "supervised_finetune",
               "labels": labels, "protocol": "leave-one-subject-out",
               "n_subjects": len(rows),
               "backbone_lr_scale": 0.1, "epochs": args.epochs,
               "max_per_class_train": args.max_per_class,
               "folds": rows, "device": device,
               "mean_auc": float(np.mean(aucs)),
               "mean_bal_acc": float(np.mean(bas)),
               "mean_sens": float(np.mean(senss)) if senss else float("nan"),
               "mean_spec": float(np.mean(specs)) if specs else float("nan"),
               "args": vars(args)}
    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nseizure finetune LOSO: AUC={summary['mean_auc']:.3f} "
          f"bal_acc={summary['mean_bal_acc']:.3f} "
          f"sens={summary['mean_sens']:.3f} spec={summary['mean_spec']:.3f} "
          f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
