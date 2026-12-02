#!/usr/bin/env python3
"""Merge per-fold result JSONs (from parallel NPU runs) into a single summary.

Usage: python3 scripts/merge_folds.py <tag> [--glob results/finetune_<tag>_foldN.json]
"""
import glob
import json
import sys

import numpy as np


def main():
    tag = sys.argv[1]
    files = sorted(glob.glob(f"results/finetune_{tag}_fold*.json"))
    if not files:
        sys.exit(f"no fold files for tag {tag}")

    results = []
    for f in files:
        with open(f) as fh:
            results.append(json.load(fh))

    results.sort(key=lambda r: r["fold"])
    accs = [r["test_acc"] for r in results]
    summary = {
        "task": "eegmmidb MI 4-class cross-subject CV (task-conditioned multi-task)",
        "model": "CBraMod + zero-init task tokens + task heads (mi/me/rest+recon)",
        "config": results[0].get("config", {}),
        "n_subjects": sum(len(r.get("test_subjects", [])) for r in results),
        "folds": len(results),
        "mean_test_acc": float(np.mean(accs)),
        "std_test_acc": float(np.std(accs)),
        "chance": 0.25,
        "fold_results": results,
        "merged_from": files,
    }
    kaccs = [r["kshot_test_acc"] for r in results if "kshot_test_acc" in r]
    if kaccs:
        summary["mean_kshot_test_acc"] = float(np.mean(kaccs))
        summary["std_kshot_test_acc"] = float(np.std(kaccs))

    out = f"results/finetune_{tag}.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"merged {len(results)} folds -> {out}")
    print(f"mean test acc: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    if kaccs:
        print(f"mean k-shot acc: {np.mean(kaccs):.4f} ± {np.std(kaccs):.4f}")


if __name__ == "__main__":
    main()
