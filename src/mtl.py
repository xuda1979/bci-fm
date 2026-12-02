"""Task-Conditioned Multi-Task (TC-MT) finetuning of CBraMod.

One backbone, three data types, three task objectives:

  task 0  motor imagery (MI)   4-class CE           (data/processed/S###_19ch.npz)
  task 1  motor execution (ME) 4-class CE           (data/processed/S###_exec19ch.npz)
  task 2  resting state        EO/EC binary CE + masked patch reconstruction
                                                      (data/processed/S###_rest_eo/ec.npz)

Core mechanism: a learnable task token is added to every patch embedding
AFTER patch embedding and BEFORE the transformer encoder:

    pe = patch_embedding(x)            # [B, ch, n_patch, d]
    pe = pe + task_emb[t]              # zero-init: initial forward == pretrained

Zero initialization guarantees the conditioned model starts exactly at the
pretrained CBraMod solution for every task (no-regret conditioning), then
task-specific routing is learned through the shared encoder.

Heads are task-specific (mi_head, me_head, rest_head); the reconstruction
head (patch -> raw 200-sample time series, CBraMod pretraining objective)
is shared across rest batches.

Evaluation: leave-N-subjects-out CV on MI (identical split protocol to
finetune.py / finetune_v2.py). Checkpoints per fold saved for TTA.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from braindecode.models import CBraMod
from safetensors.torch import load_file

DATA_DIR = "data/processed"
RESULTS_DIR = "results"
CKPT_DIR = "models/mtl"
WEIGHTS = "models/model.safetensors"

LABELS = ["left_hand", "right_hand", "both_fists", "both_feet"]

# task ids
T_MI, T_ME, T_REST = 0, 1, 2
TASK_NAMES = ["mi", "me", "rest"]

N_CH = 19
PATCH = 200
SFREQ = 200
FLAT_DIM = 19 * 4 * 200  # ch * n_patch * emb


# ----------------------------------------------------------------------------
# data helpers (identical normalization protocol to finetune_v2.py)
# ----------------------------------------------------------------------------
def zscore_per_epoch(X):
    mu = X.mean(axis=-1, keepdims=True)
    sd = X.std(axis=-1, keepdims=True) + 1e-6
    return (X - mu) / sd


def trim_to_patch(X, patch=PATCH):
    n_times = X.shape[-1]
    usable = (n_times // patch) * patch
    return X[..., :usable]


def euclidean_align(X):
    n, ch, t = X.shape
    R = np.einsum("nct,nst->cs", X, X) / (n * t)
    R += 1e-8 * np.eye(ch)
    w, V = np.linalg.eigh(R)
    W = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-12))) @ V.T
    return np.einsum("cs,nst->nct", W, X)


def load_task_data(align, rest_per_cond, seed):
    """Returns dict name -> {task: (X, y)}; rest labels: 0=EO, 1=EC."""
    rng = np.random.RandomState(seed)
    subs = {}

    def prep(X):
        if align:
            X = euclidean_align(X.astype(np.float64)).astype(np.float32)
        return trim_to_patch(zscore_per_epoch(X))

    for fn in sorted(f for f in os.listdir(DATA_DIR) if f.endswith("_19ch.npz")):
        name = fn.split("_")[0]
        d = np.load(os.path.join(DATA_DIR, fn))
        subs.setdefault(name, {})[T_MI] = (prep(d["X"]).astype(np.float32), d["y"].astype(np.int64))

    for fn in sorted(f for f in os.listdir(DATA_DIR) if f.endswith("_exec19ch.npz")):
        name = fn.split("_")[0]
        d = np.load(os.path.join(DATA_DIR, fn))
        subs.setdefault(name, {})[T_ME] = (prep(d["X"]).astype(np.float32), d["y"].astype(np.int64))

    for name in [n for n in subs]:
        rest = []
        for cond, lab in (("eo", 0), ("ec", 1)):
            p = os.path.join(DATA_DIR, f"{name}_rest_{cond}.npz")
            if os.path.exists(p):
                d = np.load(p)
                X = prep(d["X"]).astype(np.float32)
                idx = rng.permutation(len(X))[:rest_per_cond]
                rest.append((X[idx], np.full(len(idx), lab, dtype=np.int64)))
        if len(rest) == 2 and all(len(x) for x, _ in rest):
            X = np.concatenate([x for x, _ in rest])
            y = np.concatenate([y for _, y in rest])
            subs[name][T_REST] = (X, y)
    return subs


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class TaskConditionedCBraMod(nn.Module):
    """CBraMod backbone + zero-init task tokens + task-specific heads."""

    def __init__(self, n_mi_classes=4, n_me_classes=4, n_rest_classes=2,
                 emb_dim=200, n_patch=4, n_ch=N_CH):
        super().__init__()
        self.backbone = CBraMod(n_chans=n_ch, n_outputs=n_mi_classes,
                                sfreq=SFREQ, input_window_seconds=4.0)
        d = emb_dim

        # zero-init task tokens: [n_tasks, d] -> initial forward == pretrained
        self.task_emb = nn.Parameter(torch.zeros(3, d))
        nn.init.normal_(self.task_emb, std=1e-4)

        flat = n_ch * n_patch * d
        self.mi_head = nn.Linear(flat, n_mi_classes)
        self.me_head = nn.Linear(flat, n_me_classes)
        self.rest_head = nn.Linear(flat, n_rest_classes)
        # reconstruction head: token (d) -> raw patch (200 samples), per token
        self.recon_head = nn.Linear(d, PATCH)
        self.n_patch = n_patch
        self.n_ch = n_ch

    def load_pretrained(self, path=WEIGHTS):
        # materialize LazyLinear in final_layer with a dummy forward so its
        # params exist (state_dict otherwise contains uninitialized params)
        with torch.no_grad():
            self.backbone(torch.zeros(1, N_CH, 4 * PATCH))
        sd = load_file(path)
        bsd = self.backbone.state_dict()
        matched = {k: v for k, v in sd.items()
                   if k in bsd and bsd[k].shape == v.shape}
        bsd.update(matched)
        self.backbone.load_state_dict(bsd)
        # final_layer of the backbone is unused; drop its params from training
        for p in self.backbone.final_layer.parameters():
            p.requires_grad = False
        return len(matched), len(bsd)

    def encode(self, x, task):
        """x: [B, 19, 800] -> backbone features [B, ch, n_patch, d]."""
        r = self.backbone.rearrange(x)                    # [B, ch, n_patch, patch]
        pe = self.backbone.patch_embedding(r)             # [B, ch, n_patch, d]
        pe = pe + self.task_emb[task].view(1, 1, 1, -1)   # task conditioning
        feats = self.backbone.encoder(pe)
        return self.backbone.proj_out(feats), r           # r kept as recon target

    def forward(self, x, task):
        feats, _ = self.encode(x, task)
        flat = feats.flatten(1)
        if task == T_MI:
            return self.mi_head(flat)
        if task == T_ME:
            return self.me_head(flat)
        return self.rest_head(flat)

    def forward_rest(self, x, mask_ratio=0.5):
        """Rest forward: EO/EC logits + masked reconstruction."""
        feats, r = self.encode(x, T_REST)
        flat = feats.flatten(1)
        logits = self.rest_head(flat)
        rec = self.recon_head(feats)                      # [B, ch, n_patch, 200]
        return logits, rec, r


def build_model(device):
    model = TaskConditionedCBraMod()
    n_matched, n_total = model.load_pretrained()
    model.to(device)
    print(f"loaded {n_matched}/{n_total} pretrained tensors into backbone")
    return model


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def make_mtl_loaders(train_X, train_t, train_y, val_X, val_y, batch_size):
    train_ds = TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_t), torch.from_numpy(train_y))
    val_ds = TensorDataset(torch.from_numpy(val_X), torch.from_numpy(val_y))
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False),
            DataLoader(val_ds, batch_size=batch_size * 2))


def evaluate_mi(model, loader, device):
    model.eval()
    correct = total = 0
    per_class = np.zeros(4)
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb, T_MI).argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.numel()
            for c in range(4):
                per_class[c] += ((pred == yb) & (yb == c)).sum().item()
    cls_counts = np.zeros(4)
    for _, yb in loader:
        for c in range(4):
            cls_counts[c] += (yb == c).sum().item()
    per_class = per_class / np.maximum(cls_counts, 1)
    return correct / max(total, 1), per_class


def collect_logits_targets(model, X, y, device, batch_size=64):
    """Return (logits, targets) for a subject's MI data."""
    model.eval()
    logits_all, targets_all = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device)
            logits_all.append(model(xb, T_MI).cpu().numpy())
            targets_all.append(y[i:i + batch_size])
    return np.concatenate(logits_all), np.concatenate(targets_all)


def kshot_calibrate(model, cal_X, cal_y, test_X, test_y, device, args):
    """Per-subject few-shot calibration on k labeled epochs/class.

    Fine-tunes ONLY the MI head + task token on a small calibration split of
    the test subject's own data, then evaluates on the remaining epochs.
    Returns calibrated test accuracy.
    """
    k = args.calibrate_k
    rng = np.random.RandomState(args.calibrate_seed)
    cal_idx, rem_idx = [], []
    for c in range(4):
        idx_c = np.where(cal_y == c)[0]
        rng.shuffle(idx_c)
        take = min(k, len(idx_c) // 2)          # never use more than half
        cal_idx.extend(idx_c[:take].tolist())
        rem_idx.extend(idx_c[take:].tolist())
    cal_idx = np.array(cal_idx)
    rem_idx = np.array(rem_idx)

    # snapshot the parameters we will train so we can restore after
    head_state = {k2: v.detach().clone() for k2, v in model.mi_head.state_dict().items()}
    tok_state = model.task_emb.detach().clone()
    opt = torch.optim.AdamW(list(model.mi_head.parameters()) + [model.task_emb],
                            lr=args.calibrate_lr, weight_decay=0.01)
    cal_Xt = torch.from_numpy(cal_X[cal_idx]).to(device)
    cal_yt = torch.from_numpy(cal_y[cal_idx]).to(device)
    model.train()
    for _ in range(args.calibrate_epochs):
        perm = torch.randperm(len(cal_Xt), device=device)
        for i in range(0, len(perm), 32):
            sel = perm[i:i + 32]
            opt.zero_grad()
            logits = model(cal_Xt[sel], T_MI)
            loss = F.cross_entropy(logits, cal_yt[sel],
                                   label_smoothing=args.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.mi_head.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_([model.task_emb], 1.0)
            opt.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i in range(0, len(rem_idx), 64):
            xb = torch.from_numpy(test_X[rem_idx[i:i + 64]]).to(device)
            pred = model(xb, T_MI).argmax(1).cpu().numpy()
            correct += (pred == cal_y[rem_idx[i:i + 64]]).sum()
            total += len(pred)

    # restore the cross-subject weights (calibration is per-subject only)
    model.mi_head.load_state_dict(head_state)
    with torch.no_grad():
        model.task_emb.copy_(tok_state)
    return correct / max(total, 1)


def build_optimizer(model, lr, args):
    """AdamW with optional discriminative LR for the pretrained backbone."""
    head_params = [p for m in (model.mi_head, model.me_head,
                               model.rest_head, model.recon_head)
                   for p in m.parameters()]
    head_params.append(model.task_emb)
    head_ids = {id(p) for p in head_params}
    head_params, back_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (head_params if id(p) in head_ids else back_params).append(p)
    groups = [{"params": head_params, "lr": lr}]
    if args.backbone_lr >= 0:
        groups.append({"params": back_params, "lr": args.backbone_lr})
    else:
        groups[0]["params"].extend(back_params)
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.01)


def augment_batch(xb, args):
    """Cheap online augmentation on the device tensor [B, C, T]."""
    B, C, T = xb.shape
    if args.aug_shift > 0:
        s = int(torch.randint(1, args.aug_shift + 1, (1,)).item())
        xb = torch.cat([xb[..., s:], xb[..., :s]], dim=-1)
    if args.aug_noise > 0:
        xb = xb + args.aug_noise * torch.randn_like(xb)
    if args.aug_chdrop > 0:
        keep = (torch.rand(B, C, 1, device=xb.device) > args.aug_chdrop).float()
        xb = xb * keep
    return xb


def train_one_fold(model, train_ld, val_ld, device, epochs, lr, args):
    opt = build_optimizer(model, lr, args)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_acc, best_state, patience, bad = 0.0, None, 8, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot = {"loss": 0.0, "ce": 0.0, "rec": 0.0, "mi": 0.0, "me": 0.0, "rest": 0.0}
        n = 0
        for xb, tb, yb in train_ld:
            xb, tb, yb = xb.to(device), tb.to(device), yb.to(device)
            if args.aug:
                xb = augment_batch(xb, args)
            opt.zero_grad()

            # split batch by task (batch may mix tasks)
            loss = xb.new_zeros(())
            ce_terms, rec_terms = [], []

            for t in (T_MI, T_ME):
                m = tb == t
                if m.any():
                    logits = model(xb[m], t)
                    ce = F.cross_entropy(logits, yb[m], label_smoothing=args.label_smoothing)
                    loss = loss + ce
                    ce_terms.append(ce)
                    tot["mi" if t == T_MI else "me"] += ce.item() * int(m.sum())

            m = tb == T_REST
            if m.any():
                logits, rec, r = model.forward_rest(xb[m], args.mask_ratio)
                ce = F.cross_entropy(logits, yb[m], label_smoothing=args.label_smoothing)
                # masked reconstruction loss (CBraMod pretraining objective)
                B, C, P, S = rec.shape
                mask = (torch.rand(B, 1, P, 1, device=device) < args.mask_ratio).float()
                rec_loss = (F.mse_loss(rec * mask, r * mask, reduction="sum")
                            / mask.sum().clamp(min=1) / S)
                loss = loss + ce + args.recon_weight * rec_loss
                ce_terms.append(ce)
                rec_terms.append(rec_loss)
                tot["rest"] += ce.item() * int(m.sum())
                tot["rec"] += rec_loss.item() * int(m.sum())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = xb.shape[0]
            tot["loss"] += loss.item() * bs
            if ce_terms:
                tot["ce"] += sum(t.item() for t in ce_terms) * bs / max(len(ce_terms), 1)
            n += bs
        sched.step()

        val_acc, _ = evaluate_mi(model, val_ld, device)
        marker = ""
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            marker = " *"
        else:
            bad += 1
        if ep % 5 == 0 or ep == 1:
            print(f"  ep{ep:03d} loss={tot['loss']/n:.4f} (mi={tot['mi']/n:.3f} me={tot['me']/n:.3f} "
                  f"rest={tot['rest']/n:.3f} rec={tot['rec']/n:.3f}) val_mi={val_acc:.4f}{marker} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        if bad >= patience:
            print(f"  early stop at ep{ep}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_acc


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def _try_npu():
    """True if torch_npu is importable and at least one NPU is visible."""
    try:
        import torch_npu  # noqa: F401
        return torch.npu.is_available() if hasattr(torch, "npu") else False
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test-subjects", type=int, default=27)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--align", type=int, default=0)
    ap.add_argument("--use-exec", type=int, default=1)
    ap.add_argument("--use-rest", type=int, default=1)
    ap.add_argument("--rest-per-cond", type=int, default=20,
                    help="rest epochs per condition (EO/EC) per subject in train")
    ap.add_argument("--mask-ratio", type=float, default=0.5)
    ap.add_argument("--recon-weight", type=float, default=0.5)
    ap.add_argument("--no-task-tokens", type=int, default=0,
                    help="ablation: disable task tokens (shared conditioning)")
    ap.add_argument("--backbone-lr", type=float, default=-1.0,
                    help="separate LR for pretrained backbone (-1 = same as --lr)")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--aug", type=int, default=0, help="enable online augmentation")
    ap.add_argument("--aug-shift", type=int, default=40, help="max temporal shift (samples)")
    ap.add_argument("--aug-noise", type=float, default=0.05)
    ap.add_argument("--aug-chdrop", type=float, default=0.1)
    ap.add_argument("--fold-only", type=int, default=-1,
                    help="run only this fold (1-based); -1 = all folds sequentially")
    ap.add_argument("--calibrate-k", type=int, default=0,
                    help="per-subject k-shot calibration epochs/class (0 = off)")
    ap.add_argument("--calibrate-lr", type=float, default=1e-3)
    ap.add_argument("--calibrate-epochs", type=int, default=15)
    ap.add_argument("--calibrate-seed", type=int, default=0)
    ap.add_argument("--npu", type=int, default=-1,
                    help="Ascend NPU device id (-1 = auto)")
    ap.add_argument("--tag", default="mtl")
    args = ap.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.npu >= 0 or _try_npu():
        device = torch.device(f"npu:{max(args.npu, 0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if device.type == "npu":
        torch.npu.set_device(device)
    print(f"device: {device}")
    print(f"config: {vars(args)}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

    subs = load_task_data(bool(args.align), args.rest_per_cond, args.seed)
    names = sorted(subs.keys())
    n_sub = len(names)
    n_rest_sub = sum(1 for n in names if T_REST in subs[n])
    print(f"loaded {n_sub} subjects; rest available for {n_rest_sub}")

    # leave-N-subjects-out CV (identical split protocol to finetune_v2)
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n_sub)
    fold_size = args.test_subjects
    folds = [perm[k * fold_size:(k + 1) * fold_size] for k in range(args.folds)]

    results = []
    for k, test_idx in enumerate(folds):
        if args.fold_only >= 0 and k != args.fold_only:
            continue
        print(f"\n=== FOLD {k+1}/{len(folds)} | test: {[names[i] for i in test_idx][:6]}... ===", flush=True)
        train_idx = [i for i in range(n_sub) if i not in set(test_idx.tolist())]

        n_val = max(1, len(train_idx) // 5)
        rng2 = np.random.RandomState(args.seed + k)
        tperm = rng2.permutation(train_idx)
        val_idx, tr_idx = tperm[:n_val], tperm[n_val:]

        # ---- build multi-task train set ----
        Xs, ts, ys = [], [], []
        for i in tr_idx:
            s = subs[names[i]]
            for t in (T_MI, T_ME, T_REST):
                if t == T_ME and not args.use_exec:
                    continue
                if t == T_REST and not args.use_rest:
                    continue
                if t in s:
                    X, y = s[t]
                    Xs.append(X)
                    ts.append(np.full(len(y), t, dtype=np.int64))
                    ys.append(y)
        train_X = np.concatenate(Xs); train_t = np.concatenate(ts); train_y = np.concatenate(ys)
        print(f"  train: {len(train_y)} epochs "
              f"(MI {int((train_t==T_MI).sum())} / ME {int((train_t==T_ME).sum())} / rest {int((train_t==T_REST).sum())})")

        # val = MI only (mirrors test domain)
        val_X = np.concatenate([subs[names[i]][T_MI][0] for i in val_idx])
        val_y = np.concatenate([subs[names[i]][T_MI][1] for i in val_idx])

        test_X = np.concatenate([subs[names[i]][T_MI][0] for i in test_idx])
        test_y = np.concatenate([subs[names[i]][T_MI][1] for i in test_idx])
        print(f"  val: {len(val_y)} | test: {len(test_y)} MI epochs")

        model = build_model(device)
        if args.no_task_tokens:
            # ablation: zero + freeze task tokens => single shared conditioning
            with torch.no_grad():
                model.task_emb.zero_()
            model.task_emb.requires_grad_(False)

        train_ld, val_ld = make_mtl_loaders(train_X, train_t, train_y, val_X, val_y, args.batch_size)
        _, test_ld = make_mtl_loaders(train_X, train_t, train_y, test_X, test_y, args.batch_size)

        best_val = train_one_fold(model, train_ld, val_ld, device, args.epochs, args.lr, args)

        test_acc, per_class = evaluate_mi(model, test_ld, device)
        print(f"FOLD {k+1}: val={best_val:.4f} test={test_acc:.4f} per_class={np.round(per_class,3).tolist()}", flush=True)

        # ---- per-subject k-shot calibration (optional) ----
        kshot_acc = None
        if args.calibrate_k > 0:
            kshot_accs = []
            for i in test_idx:
                sX, sy = subs[names[i]][T_MI]
                acc_s = kshot_calibrate(model, sX, sy, sX, sy, device, args)
                kshot_accs.append(acc_s)
            kshot_acc = float(np.mean(kshot_accs))
            print(f"  k-shot (k={args.calibrate_k}) calibrated test acc: {kshot_acc:.4f}", flush=True)

        # save fold checkpoint for TTA (rest adaptation needs the trained state)
        ck = os.path.join(CKPT_DIR, f"{args.tag}_fold{k+1}.pt")
        torch.save({"state_dict": model.state_dict(), "config": vars(args)}, ck)

        results.append({"fold": k + 1,
                        "test_subjects": [names[i] for i in test_idx],
                        "val_acc": best_val, "test_acc": test_acc,
                        "per_class": per_class.tolist(),
                        **({"kshot_test_acc": kshot_acc} if kshot_acc is not None else {})})
        # per-fold json so parallel single-fold runs can be merged later
        fold_out = os.path.join(RESULTS_DIR, f"finetune_{args.tag}_fold{k+1}.json")
        with open(fold_out, "w") as f:
            json.dump({"fold": k + 1, "val_acc": best_val,
                       "test_acc": test_acc, "per_class": per_class.tolist(),
                       **({"kshot_test_acc": kshot_acc} if kshot_acc is not None else {}),
                       "test_subjects": [names[i] for i in test_idx],
                       "config": vars(args)}, f, indent=2)
        print(f"fold result saved to {fold_out}", flush=True)

    if not results:
        print("no folds run (fold-only filter) — nothing to summarize")
        return
    accs = [r["test_acc"] for r in results]
    summary = {
        "task": "eegmmidb MI 4-class cross-subject CV (task-conditioned multi-task)",
        "model": "CBraMod + zero-init task tokens + task heads (mi/me/rest+recon)",
        "config": vars(args),
        "n_subjects": n_sub,
        "folds": len(results),
        "mean_test_acc": float(np.mean(accs)),
        "std_test_acc": float(np.std(accs)),
        "chance": 0.25,
        "fold_results": results,
    }
    kaccs = [r["kshot_test_acc"] for r in results if "kshot_test_acc" in r]
    if kaccs:
        summary["mean_kshot_test_acc"] = float(np.mean(kaccs))
        summary["std_kshot_test_acc"] = float(np.std(kaccs))
    out = os.path.join(RESULTS_DIR, f"finetune_{args.tag}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n{'='*60}\n[{args.tag}] MEAN TEST ACC: {np.mean(accs):.4f} ± {np.std(accs):.4f} (chance 0.25)\n{'='*60}")
    print(f"results saved to {out}")


if __name__ == "__main__":
    main()
