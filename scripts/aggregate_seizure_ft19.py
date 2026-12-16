import json, sys, os
RES = "/Users/daxu/software/bci-fm/results"
ft = os.path.join(RES, "seizure_ft19.json")
pr = os.path.join(RES, "seizure_probe19.json")
if not os.path.exists(ft):
    print("NO_JSON"); sys.exit(0)
F = json.load(open(ft)); P = json.load(open(pr))
print("=== FINETUNE 19-subj LOSO ===")
print(f"n_subj={F.get('n_subjects')} folds={len(F.get('folds',[]))}")
print(f"mean_auc={F['mean_auc']:.4f} bal={F['mean_bal_acc']:.4f} "
      f"sens={F.get('mean_sens',float('nan')):.4f} spec={F.get('mean_spec',float('nan')):.4f}")
print("=== PROBE 19-subj LOSO ===")
print(f"mean_auc={P['mean_auc']:.4f} bal={P['mean_bal_acc']:.4f} "
      f"sens={P.get('mean_sens',float('nan')):.4f} spec={P.get('mean_spec',float('nan')):.4f}")
print("=== DELTA (ft - probe) ===")
print(f"AUC {F['mean_auc']-P['mean_auc']:+.4f}  bal {F['mean_bal_acc']-P['mean_bal_acc']:+.4f}")
# per-subject both
pby = {f['subject']: f for f in P['folds']}
print("=== PER SUBJECT: subject  ft_auc ft_bal | probe_auc probe_bal ===")
for f in F.get('folds', []):
    s = f.get('subject') or f.get('subj') or '?'
    pp = pby.get(s, {})
    print(f"  {s:8s} ft_auc={f['auc']:.3f} ft_bal={f['bal_acc']:.3f} | "
          f"pr_auc={pp.get('auc',float('nan')):.3f} pr_bal={pp.get('bal_acc',float('nan')):.3f}")
