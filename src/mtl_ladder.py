"""Emit the MTL negative-transfer ladder as a markdown table (for paper section AF).

Reads the four 19-task MTL runs plus the matched-3-fold probe, and reports both
the full-19-task view and the matched 16-task subset where the probe and the MTL
runs share the identical subject split (the only apples-to-apples view).

Usage: python3 src/mtl_ladder.py [--md]
"""
import json
import os
import statistics
import sys


def per_task(path):
    if not os.path.exists(path):
        return {}
    d = json.load(open(path))
    acc = {}
    for fo in d.get("folds", []):
        for t, v in fo.get("per_task", {}).items():
            b = v.get("bal") if isinstance(v, dict) else None
            if b is not None:
                acc.setdefault(t, []).append(b)
    return {t: statistics.mean(v) for t, v in acc.items()}


def mean(d, keys=None):
    if keys is None:
        vals = list(d.values())
    else:
        vals = [d[k] for k in keys if k in d]
    return statistics.mean(vals) if vals else float("nan"), len(vals)


def main():
    runs = {
        "frozen-joint": "results/mtl_frozen19_long.json",
        "shared-LoRA": "results/mtl_lora19.json",
        "per-task-LoRA": "results/mtl_pertasklora19.json",
        "naive-joint": "results/mtl_unified19.json",
    }
    tables = {k: per_task(v) for k, v in runs.items()}

    pm = json.load(open("results/probe_matched3.json"))
    probe = {r["task"]: r["mean_bal"] for r in pm["tasks"]}
    sub = sorted(probe.keys())

    order = ["naive-joint", "frozen-joint", "shared-LoRA", "per-task-LoRA"]
    full = {k: mean(tables[k]) for k in order}
    matched = {k: mean(tables[k], sub) for k in order}
    probe_m = mean(probe)[0]

    if "--md" in sys.argv:
        print("| 方案 | 全 19 任务均值 | 匹配 16 任务均值 |")
        print("|---|---|---|")
        label = {
            "naive-joint": "朴素联训（全参数）",
            "frozen-joint": "冻结主干联训（仅头）",
            "shared-LoRA": "共享低秩适配（rank8）",
            "per-task-LoRA": "逐任务低秩适配（rank8）",
        }
        for k in order:
            f = full[k][0]
            m = matched[k][0]
            print(f"| {label[k]} | {f:.4f} | {m:.4f} |")
        print(f"| 逐任务冻结特征探针 | {mean(probe)[0]:.4f}* | {probe_m:.4f} |")
        print("")
        print("*探针为 5 折（协议不同，仅供参照）")
    else:
        print("=== full 19-task ===")
        for k in order:
            m, n = full[k]
            print(f"  {k:16s} {m:.4f} (n={n})")
        print("=== matched 16-task subset ===")
        for k in order:
            m, n = matched[k]
            print(f"  {k:16s} {m:.4f} (n={n})")
        print(f"  {'probe-matched':16s} {probe_m:.4f} (n={len(sub)})")


if __name__ == "__main__":
    main()
