"""
Unified cross-disease multi-task model: one shared CBraMod trunk + per-task heads.

Loads N canonical 19x200 task npz files (data/processed_unified/*.npz), keeps a
single frozen-pretrained-initialised backbone and a Linear(200, n_cls) head per
task (identical semantics to CBraMod's pretrain head). Trains jointly by
round-robin over tasks, then evaluates each task with subject-disjoint folds and
reports balanced accuracy so it can be compared to the single-task finetune.

  python3 src/mtl_unified.py --tasks mortality miso aud_alcohol ... \
      --folds 1 --epochs 8 --max-per-task 40
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from braindecode.models import CBraMod
from safetensors.torch import load_file

WEIGHTS = "models/model.safetensors"
RESULTS_DIR = "results"
UNIFIED = "data/processed_unified"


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


class Task:
    """One task: memmap windows (n,19,200) fp16, integer labels, subject ids."""

    def __init__(self, name):
        self.name = name
        path = os.path.join(UNIFIED, f"{name}.npz")
        d = np.load(path, mmap_mode="r", allow_pickle=True)
        self.X = d["x"]                                   # fp16 memmap on disk
        self.y = np.asarray(d["y"]).astype(np.int64)
        self.groups = np.asarray([str(g) for g in d["groups"]])
        self.n_cls = int(len(np.unique(self.y)))
        self.subjects = sorted(set(self.groups.tolist()))

    def batch(self, idx):
        x = np.asarray(self.X[idx]).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(self.y[idx])


class Head(nn.Module):
    """Per-task head matching CBraMod pretrain head: Linear(200, n_cls) then
    mean-pool over (channel, time) logits -> [B, n_cls]."""

    def __init__(self, d_model, n_cls):
        super().__init__()
        self.lin = nn.Linear(d_model, n_cls)

    def forward(self, feat):
        logits = self.lin(feat)              # [B, C, 1, n_cls]
        return logits.mean(dim=(1, 2))       # [B, n_cls]


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a low-rank update: y = Wx + (B A)x * scale."""

    def __init__(self, base, rank=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        in_f, out_f = base.in_features, base.out_features
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.zeros(rank, in_f, device=dev, dtype=dt))
        self.B = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        nn.init.zeros_(self.B)

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def inject_lora(module, rank):
    """Replace every nn.Linear leaf under `module` with a LoRALinear.

    Skips `out_proj`: nn.MultiheadAttention reads `out_proj.weight` directly in
    its fused forward, which a wrapper module does not expose. LoRA still lands on
    the FFN (linear1/linear2) and patch-embedding projections.
    """
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name != "out_proj":
            setattr(module, name, LoRALinear(child, rank=rank))
            n += 1
        else:
            n += inject_lora(child, rank)
    return n


# Task currently being evaluated/trained, read by PerTaskLoRALinear.forward.
_ACTIVE_TASK = None


class PerTaskLoRALinear(nn.Module):
    """Frozen base nn.Linear with an independent LoRA update *per task*.

    Adapter banks are switched by the module-level `_ACTIVE_TASK` set in
    MultiTaskModel.forward, so one shared frozen trunk carries task-isolated
    adapters without any cross-task interference in the adapter parameters.
    """

    def __init__(self, base, rank, task_names, alpha=16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        in_f, out_f = base.in_features, base.out_features
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for t in task_names:
            a = nn.Parameter(torch.zeros(rank, in_f, device=dev, dtype=dt))
            b = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=dt))
            nn.init.kaiming_uniform_(a, a=5 ** 0.5)
            nn.init.zeros_(b)
            self.A[t] = a
            self.B[t] = b

    def forward(self, x):
        t = _ACTIVE_TASK
        return self.base(x) + (x @ self.A[t].t() @ self.B[t].t()) * self.scale


def inject_pertask_lora(module, rank, task_names):
    """Like inject_lora but each leaf gets a bank of per-task adapters."""
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name != "out_proj":
            setattr(module, name,
                    PerTaskLoRALinear(child, rank=rank, task_names=task_names))
            n += 1
        else:
            n += inject_pertask_lora(child, rank, task_names)
    return n


class MultiTaskModel(nn.Module):
    def __init__(self, task_names, n_cls_map, d_model=200, lora_rank=0,
                 pertask_rank=0):
        super().__init__()
        self.backbone = CBraMod(n_chans=19, n_outputs=n_cls_map[task_names[0]],
                                sfreq=200, input_window_seconds=1.0)
        sd = load_file(WEIGHTS)
        msd = self.backbone.state_dict()
        matched = {k: v for k, v in sd.items()
                   if k in msd and msd[k].shape == v.shape}
        msd.update(matched)
        self.backbone.load_state_dict(msd)
        self.backbone.final_layer = nn.Identity()
        self.matched = len(matched)
        self.n_lora = 0
        if lora_rank > 0:
            self.n_lora = inject_lora(self.backbone, lora_rank)
        if pertask_rank > 0:
            self.n_lora = inject_pertask_lora(self.backbone, pertask_rank,
                                              task_names)
        self.heads = nn.ModuleDict(
            {t: Head(d_model, n_cls_map[t]) for t in task_names})
        self.task_names = task_names

    def forward(self, task, x):
        global _ACTIVE_TASK
        _ACTIVE_TASK = task
        feat = self.backbone(x)              # [B, C, 1, T]
        return self.heads[task](feat)


@torch.no_grad()
def evaluate_task(model, task, val_idx, dev, bs):
    model.eval()
    preds = np.empty(len(val_idx), dtype=np.int64)
    for s in range(0, len(val_idx), bs):
        chunk = val_idx[s:s + bs]
        xb, yb = task.batch(chunk)
        preds[s:s + len(chunk)] = model(task.name, xb.to(dev)).argmax(-1).cpu().numpy()
    y = task.y[val_idx]
    acc = float((preds == y).mean())
    bals = [float((preds[y == c] == c).mean()) for c in range(task.n_cls)
            if (y == c).sum() > 0]
    return acc, float(np.mean(bals))


def split(task, folds, fold, holdout_frac=0.2):
    if folds == 1:
        rng = np.random.default_rng(fold)
        order = list(task.subjects)
        rng.shuffle(order)
        n_te = max(1, int(round(len(order) * holdout_frac)))
        te_subj = set(order[:n_te])
    else:
        te_subj = set(task.subjects[fold::folds])
    mask = np.isin(task.groups, list(te_subj))
    tr = np.where(~mask)[0].astype(np.int64)
    te = np.where(mask)[0].astype(np.int64)
    return tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--folds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-per-task", type=int, default=40)
    ap.add_argument("--tag", default="mtl_unified")
    ap.add_argument("--freeze-trunk", action="store_true",
                    help="keep pretrained CBraMod trunk frozen; train heads only")
    ap.add_argument("--lora-rank", type=int, default=0,
                    help="if >0, inject per-model LoRA adapters into frozen trunk")
    ap.add_argument("--pertask-lora", type=int, default=0,
                    help="if >0, inject per-task LoRA adapter banks (task-isolated)")
    ap.add_argument("--save-model", default=None,
                    help="if set, save the fold's trunk+heads+adapters to this "
                         "path (torch .pt) for later mtl_infer.py serving")
    args = ap.parse_args()

    names = args.tasks or [
        "mortality", "miso", "ieem", "ds007427", "eegmi", "aud_alcohol",
        "pdio", "autism", "covid", "anxiety", "photic", "cln3", "sleepdep",
        "phantom", "psychosis", "levodopa", "amphetamine", "tsadhd",
        "122_uci_eeg"]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    dev = device()

    tasks = {n: Task(n) for n in names}
    n_cls_map = {n: tasks[n].n_cls for n in names}
    print(f"device={dev} tasks={len(names)} folds={args.folds} "
          f"epochs={args.epochs} max_per_task={args.max_per_task}", flush=True)
    for n in names:
        t = tasks[n]
        print(f"  {n:14s} n={len(t.y):6d} cls={t.n_cls} subj={len(t.subjects)}",
              flush=True)

    fold_results = []
    for fold in range(args.folds):
        splits = {n: split(tasks[n], args.folds, fold) for n in names}
        model = MultiTaskModel(names, n_cls_map, lora_rank=args.lora_rank,
                               pertask_rank=args.pertask_lora).to(dev)
        print(f"fold{fold}: loaded {model.matched} pretrained tensors"
              f" lora_modules={model.n_lora}", flush=True)
        if args.freeze_trunk or args.lora_rank > 0 or args.pertask_lora > 0:
            for p in model.backbone.parameters():
                p.requires_grad = False
            # Re-enable adapter params (names end .A/.B or .A.<task>/.B.<task>).
            def _is_adapter(n):
                return n.endswith(".A") or n.endswith(".B") \
                    or ".A." in n or ".B." in n
            lora_params = [p for n, p in model.backbone.named_parameters()
                           if _is_adapter(n)]
            for p in lora_params:
                p.requires_grad = True
            body = lora_params
            if args.pertask_lora > 0:
                tag = "per-task LoRA"
            elif args.lora_rank > 0:
                tag = "shared LoRA"
            else:
                tag = "heads only"
            print(f"  trunk frozen ({tag}; {len(lora_params)} adapter tensors)",
                  flush=True)
        else:
            body = list(model.backbone.parameters())
        head_params = list(model.heads.parameters())
        opt = torch.optim.AdamW([
            {"params": body, "lr": args.lr * 0.1},
            {"params": head_params, "lr": args.lr},
        ])
        crit = nn.CrossEntropyLoss()
        rng = np.random.default_rng(fold)

        for ep in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            tot = 0.0
            nb = 0
            for n in names:
                tr, _ = splits[n]
                nsteps = min(args.max_per_task, max(1, len(tr) // args.bs))
                for _ in range(nsteps):
                    idx = rng.choice(tr, size=min(args.bs, len(tr)), replace=False)
                    xb, yb = tasks[n].batch(idx)
                    logits = model(n, xb.to(dev))
                    loss = crit(logits, yb.to(dev))
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    tot += loss.item()
                    nb += 1
            print(f"  fold{fold} ep{ep:02d} loss={tot/max(nb,1):.4f} "
                  f"tasks={len(names)} [{time.time()-t0:.0f}s]", flush=True)

        per_task = {}
        accs, bals = [], []
        for n in names:
            _, te = splits[n]
            acc, bal = evaluate_task(model, tasks[n], te, dev, args.bs * 2)
            per_task[n] = {"acc": round(acc, 4), "bal": round(bal, 4),
                           "n_cls": tasks[n].n_cls, "n_subj": len(tasks[n].subjects)}
            accs.append(acc)
            bals.append(bal)
            print(f"  [{n:14s}] acc={acc:.4f} bal={bal:.4f}", flush=True)
        fold_results.append({"fold": fold, "per_task": per_task,
                             "mean_acc": float(np.mean(accs)),
                             "mean_bal": float(np.mean(bals)),
                             "above_chance": int(sum(b > 0.5 for b in bals))})
        if args.save_model and fold_results[-1]["mean_bal"] == max(
                r["mean_bal"] for r in fold_results):
            torch.save({"state_dict": model.state_dict(),
                        "tasks": names, "n_cls": n_cls_map,
                        "lora_rank": args.lora_rank,
                        "pertask_lora": args.pertask_lora,
                        "fold": fold,
                        "mean_bal": fold_results[-1]["mean_bal"]},
                       args.save_model)
            print(f"  saved model -> {args.save_model} (fold{fold} "
                  f"bal={fold_results[-1]['mean_bal']:.4f})", flush=True)
        print(f"fold{fold}: mean_acc={np.mean(accs):.4f} mean_bal={np.mean(bals):.4f} "
              f"above_chance={fold_results[-1]['above_chance']}/{len(names)}", flush=True)

    out = os.path.join(RESULTS_DIR, f"{args.tag}.json")
    json.dump({"tasks": names, "folds": fold_results,
               "epochs": args.epochs, "max_per_task": args.max_per_task,
               "device": dev}, open(out, "w"), indent=2)
    mean_bal = np.mean([f["mean_bal"] for f in fold_results])
    print(f"\nUnified MTL ({len(names)} tasks): mean per-task bal={mean_bal:.3f} -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
