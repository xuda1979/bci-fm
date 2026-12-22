"""Compare multi-task variants vs per-task frozen-feature upper bound (probe).

Reads results/mtl_unified19.json (naive joint), results/mtl_frozen19_long.json
(frozen trunk, long budget), and the per-task probe results, printing a per-task
table plus means so we can judge whether negative transfer comes from the frozen
representation or from joint optimisation.
"""
import glob
import json
import os

# ds007427 has NO probe file (only finetune/eegnet), so it is left out of the
# frozen-feature upper bound rather than substituted with a finetuned number.
PROBE_ALIAS = {"aud_alcohol": "aud", "122_uci_eeg": "cogload"}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def per_task_mean_bal(d):
    """Average bal over folds for an mtl result dict -> {task: mean_bal}."""
    if not d:
        return {}
    acc = {}
    for fo in d["folds"]:
        for t, m in fo["per_task"].items():
            acc.setdefault(t, []).append(m["bal"])
    return {t: sum(v) / len(v) for t, v in acc.items()}


def probe_bal(name):
    """Per-task probe (frozen-feature LR) balanced accuracy, averaged over folds."""
    f = f"results/{PROBE_ALIAS.get(name, name)}_probe.json"
    d = load(f)
    if not d:
        return None
    for k in ("mean_bal_acc", "mean_bal", "bal_acc"):
        if k in d:
            return d[k]
    vals = []
    for fo in d.get("folds", []):
        if isinstance(fo, dict):
            for k in ("bal_acc", "bal", "balanced_accuracy"):
                if k in fo:
                    vals.append(fo[k]); break
        elif isinstance(fo, list) and len(fo) >= 3 and isinstance(fo[2], (int, float)):
            vals.append(fo[2])
    return sum(vals) / len(vals) if vals else None


def main():
    naive = per_task_mean_bal(load("results/mtl_unified19.json"))
    frozen = per_task_mean_bal(load("results/mtl_frozen19_long.json"))
    lora = per_task_mean_bal(load("results/mtl_lora19.json"))
    plora = per_task_mean_bal(load("results/mtl_pertasklora19.json"))
    tasks = sorted(set(naive) | set(frozen) | set(lora) | set(plora))
    print(f"{'task':14s} {'naive':>7s} {'frozen':>7s} {'lora':>7s} {'plora':>7s} {'probe':>7s} {'plora-p':>8s}")
    nv, fv, lv, pv, plv = [], [], [], [], []
    for t in tasks:
        p = probe_bal(t)
        n, fr, lo, pl = naive.get(t), frozen.get(t), lora.get(t), plora.get(t)
        nv.append(n); fv.append(fr); lv.append(lo); plv.append(pl)
        if p is not None:
            pv.append(p)
        dplp = (pl - p) if (pl is not None and p is not None) else None
        print(f"{t:14s} "
              f"{'' if n is None else f'{n:7.3f}'} "
              f"{'' if fr is None else f'{fr:7.3f}'} "
              f"{'' if lo is None else f'{lo:7.3f}'} "
              f"{'' if pl is None else f'{pl:7.3f}'} "
              f"{'' if p is None else f'{p:7.3f}'} "
              f"{'' if dplp is None else f'{dplp:+8.3f}'}")

    def m(v):
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else float('nan')

    print(f"\nmean naive  = {m(nv):.4f}  (n={len([x for x in nv if x is not None])})")
    if any(x is not None for x in fv):
        print(f"mean frozen = {m(fv):.4f}  (n={len([x for x in fv if x is not None])})")
    if any(x is not None for x in lv):
        print(f"mean lora   = {m(lv):.4f}  (n={len([x for x in lv if x is not None])})")
    if any(x is not None for x in plv):
        print(f"mean plora  = {m(plv):.4f}  (n={len([x for x in plv if x is not None])})  <- per-task adapters")
    print(f"mean probe  = {m(pv):.4f}  (n={len(pv)})  <- per-task frozen-feature upper bound")

    # Matched-subset ladder: restrict every row to the tasks present in the
    # matched-3-fold probe (results/probe_matched3.json), so all numbers use the
    # SAME subjects/split and the same task set. This is the fair comparison the
    # paper's section AF cites.
    pm = load("results/probe_matched3.json")
    if pm:
        pmbal = {r["task"]: r["mean_bal"] for r in pm["tasks"]}
        sub = set(pmbal)
        print(f"\n=== matched-3-fold subset ({len(sub)} tasks, same split for all) ===")
        rows = {"naive": naive, "frozen": frozen, "lora": lora, "plora": plora}
        out = {}
        for name, d in rows.items():
            vals = [d[t] for t in sub if t in d]
            out[name] = sum(vals) / len(vals) if vals else float("nan")
        probe_m = sum(pmbal.values()) / len(pmbal)
        for name in ("naive", "frozen", "lora", "plora"):
            n = len([t for t in sub if t in rows[name]])
            if n:
                print(f"  mean {name:6s} = {out[name]:.4f}  (n={n})")
        print(f"  mean probe  = {probe_m:.4f}  (n={len(pmbal)})  <- per-task upper bound, matched")


if __name__ == "__main__":
    main()
