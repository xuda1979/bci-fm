"""Frozen-feature probe at the SAME 3-fold subject split MTL uses.

MTL (src/mtl_unified.py) splits by te_subj = subjects[fold::folds] with
subjects = sorted(set(groups)). The per-task probe JSONs used 5 folds, so the
"probe upper bound" number in the paper was not protocol-matched. This script
re-runs the identical frozen features + LogisticRegression classifier at 3
folds with MTL's exact split, over every task that has a cached .npy.

  python3 src/probe_matched3.py            # all cached tasks
  python3 src/probe_matched3.py --folds 5  # sanity: should reproduce probe jsons
"""
import argparse
import glob
import json
import os

import numpy as np

CACHE = "results/_featcache"


def split_idx(groups, uniq, folds, fold):
    te_subj = set(uniq[fold::folds])
    te = np.array([i for i, s in enumerate(groups) if s in te_subj], dtype=np.int64)
    tr = np.array([i for i, s in enumerate(groups) if s not in te_subj], dtype=np.int64)
    return tr, te


def eval_task(name, cache_file, folds, jobs=2):
    npz = f"data/processed_unified/{name}.npz"
    if not os.path.exists(npz):
        return None
    d = np.load(npz, mmap_mode="r", allow_pickle=True)
    y = np.asarray(d["y"]).astype(np.int64)
    groups = np.asarray([str(g) for g in d["groups"]])
    del d
    F = np.load(cache_file)
    if len(F) != len(y):
        print(f"  SKIP {name}: cache {len(F)} != labels {len(y)}")
        return None
    n_cls = int(len(np.unique(y)))
    uniq = sorted(set(groups.tolist()))
    from sklearn.linear_model import LogisticRegression
    bals, accs = [], []
    for fold in range(folds):
        tr, te = split_idx(groups, uniq, folds, fold)
        if len(te) == 0 or len(tr) == 0:
            continue
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        Xtr, Xte = (F[tr] - mu) / sd, (F[te] - mu) / sd
        clf = LogisticRegression(max_iter=2000, n_jobs=jobs)
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xte)
        yte = y[te]
        accs.append(float((pred == yte).mean()))
        bals.append(float(np.mean([(pred[yte == c] == c).mean()
                                   for c in range(n_cls) if (yte == c).sum() > 0])))
    return {"task": name, "n_cls": n_cls, "n_subjects": len(uniq),
            "n_trials": int(len(y)), "mean_bal": float(np.mean(bals)),
            "std_bal": float(np.std(bals)), "mean_acc": float(np.mean(accs))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--tag", default="probe_matched3")
    args = ap.parse_args()

    # cache file convention: <taskprefix>_<tag>.npy ; map task -> cache by
    # matching the npz basename against the cache filename prefix.
    caches = sorted(glob.glob(os.path.join(CACHE, "*.npy")))
    tasks = [os.path.basename(p)[:-4] for p in glob.glob("data/processed_unified/*.npz")]
    results = []
    for name in sorted(tasks):
        # find a cache whose size matches this task's label count
        npz = f"data/processed_unified/{name}.npz"
        d = np.load(npz, mmap_mode="r", allow_pickle=True)
        n = len(d["y"])
        del d
        match = None
        for c in caches:
            F = np.load(c, mmap_mode="r")
            if len(F) == n and name.split("_")[0] in os.path.basename(c):
                match = c
                break
        if match is None:
            continue
        r = eval_task(name, match, args.folds)
        if r:
            print(f"{name:24s} folds={args.folds} bal={r['mean_bal']:.3f} "
                  f"acc={r['mean_acc']:.3f} n_sub={r['n_subjects']} cls={r['n_cls']}",
                  flush=True)
            results.append(r)

    vals = [r["mean_bal"] for r in results]
    summary = {"folds": args.folds, "tasks": results,
               "mean_bal": float(np.mean(vals)), "n_tasks": len(vals)}
    out = f"results/{args.tag}.json"
    json.dump(summary, open(out, "w"), indent=2)
    print(f"\nmatched-{args.folds}-fold probe over {len(vals)} tasks: "
          f"mean_bal {np.mean(vals):.4f} -> {out}")


if __name__ == "__main__":
    main()
