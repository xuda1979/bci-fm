"""Serve many task outputs from ONE saved multi-task checkpoint.

Rebuilds the exact architecture recorded in the .pt (trunk + per-task heads +
optional LoRA / per-task LoRA adapters), loads weights, and predicts for any of
the tasks it was trained on. This is the deployable "one model -> many task
outputs" artifact produced by `src/mtl_unified.py --save-model PATH`.

  # predict on a task's held-out windows (sanity: reproduces eval accuracy)
  python3 src/mtl_infer.py --model models/mtl_pertask.pt --task cln3 --folds 3

  # batch predict every task the checkpoint knows
  python3 src/mtl_infer.py --model models/mtl_pertask.pt --all --folds 3

  # single-window inference from a .npy of shape (19,200)
  python3 src/mtl_infer.py --model models/mtl_pertask.pt --task cln3 \
      --window some_window.npy
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

# allow `python3 src/mtl_infer.py` from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mtl_unified import (MultiTaskModel, Task, device, evaluate_task,
                             split)


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    names = list(ck["tasks"])
    n_cls = {k: int(v) for k, v in ck["n_cls"].items()}
    model = MultiTaskModel(names, n_cls,
                           lora_rank=int(ck.get("lora_rank", 0)),
                           pertask_rank=int(ck.get("pertask_lora", 0)))
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    # LoRA wrappers add adapter keys; trunk/heads must match exactly.
    bad = [k for k in missing if ".A" not in k and ".B" not in k]
    if bad:
        raise SystemExit(f"checkpoint mismatch, {len(bad)} non-adapter keys "
                         f"missing e.g. {bad[:3]}")
    model.to(dev).eval()
    meta = {"tasks": names, "n_cls": n_cls, "fold": ck.get("fold"),
            "mean_bal": ck.get("mean_bal"),
            "lora_rank": ck.get("lora_rank", 0),
            "pertask_lora": ck.get("pertask_lora", 0)}
    return model, meta


@torch.no_grad()
def predict_windows(model, task_name, x, dev, bs=256):
    """x: float array (n,19,200) or (19,200) -> predicted class ids + probs."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    outs = []
    for s in range(0, len(x), bs):
        xb = torch.from_numpy(x[s:s + bs]).to(dev)
        outs.append(torch.softmax(model(task_name, xb), dim=-1).cpu().numpy())
    probs = np.concatenate(outs, 0)
    return probs.argmax(1), probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--window", default=None,
                    help="path to a .npy of shape (19,200) for single predict")
    ap.add_argument("--folds", type=int, default=3,
                    help="fold count for the held-out split sanity check")
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    dev = device()
    model, meta = load_model(args.model, dev)
    print(f"loaded {args.model}: tasks={len(meta['tasks'])} "
          f"fold={meta['fold']} mean_bal={meta['mean_bal']} "
          f"lora_rank={meta['lora_rank']} pertask_lora={meta['pertask_lora']}",
          flush=True)

    if args.window:
        tname = args.task or meta["tasks"][0]
        x = np.load(args.window)
        cls, probs = predict_windows(model, tname, x, dev)
        print(f"task={tname} pred_class={int(cls[0])} "
              f"probs={np.round(probs[0], 4).tolist()}", flush=True)
        return

    targets = meta["tasks"] if args.all else [args.task]
    if targets == [None]:
        raise SystemExit("give --task NAME, --all, or --window FILE")
    report = {}
    for n in targets:
        if n not in meta["tasks"]:
            raise SystemExit(f"task {n} not in checkpoint {meta['tasks']}")
        task = Task(n)
        _, te = split(task, args.folds, args.fold)
        acc, bal = evaluate_task(model, task, te, dev, args.folds and 256)
        cls, _ = predict_windows(model, n, np.asarray(task.X[te]), dev)
        agree = float((cls == task.y[te]).mean())
        report[n] = {"acc": round(acc, 4), "bal": round(bal, 4),
                     "n_eval": int(len(te)), "n_cls": task.n_cls}
        print(f"  {n:14s} bal={bal:.4f} acc={acc:.4f} n={len(te)}", flush=True)
    if args.all:
        m = float(np.mean([r["bal"] for r in report.values()]))
        print(f"\nmean bal over {len(report)} tasks = {m:.4f}", flush=True)


if __name__ == "__main__":
    main()
