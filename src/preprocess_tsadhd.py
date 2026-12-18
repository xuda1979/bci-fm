"""TS/ADHD children EEG preprocessing for CBraMod.

Source: Zenodo 24131370 "EEG Dataset for Classification of Tourette Syndrome,
ADHD, and Their Comorbidity in Children"
  https://zenodo.org/records/24131370

Four zips (one per group): EEG_TS_ADHD.zip, EEG_TS.zip, EEG_ADHD.zip, EEG_TDC.zip
Each zip: <GROUP>_<NNN>/subject_metadata.json + trial_XXX.json per trial.

Trial schema (per JSON):
  eeg:         [32, 160] float (2 decimal places), 128 Hz, epoch -0.25s..+1.0s
  ts_label:    0/1
  adhd_label:  0/1
  group_index: 0=TDC 1=TS 2=ADHD 3=TS_ADHD
  channels:    32ch as listed in subject_metadata.json
  trial_quality: int quality flag

This script maps the 32ch -> the CBraMod 19ch montage (17 exact name
matches; O1/O2 filled from nearest 1020 positions PO7/PO3 and PO4/PO8,
same policy as map_to_19ch in preprocess_unified.py), upsamples
128 -> 200 Hz (linear interp),
windows a fixed 200 samples (1 s) per trial, and writes
  data/processed_unified/tsadhd.npz    (4-class: group_index)
Subjects are disjoint across CV folds (groups = subject ids).

Usage:
  python3 src/preprocess_tsadhd.py --data-dir data/raw/ophtha/tsadhd
"""
import argparse
import glob
import json
import os
import zipfile
import warnings

import numpy as np

warnings.filterwarnings("ignore")

CBRAMOD_19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
              "T7", "C3", "Cz", "C4", "T8",
              "P7", "P3", "Pz", "P4", "P8",
              "O1", "O2"]


def pick_19_from_names(chans):
    """Map an arbitrary source channel list onto the CBraMod 19-ch grid.

    Same policy as map_to_19ch in preprocess_unified.py: each of the 19
    target electrodes picks the source channel whose standard_1020 2D
    position is nearest (O1/O2 -> PO7/PO3/PO4/PO8/Oz neighbours here).
    Returns (pick_idx[19], have[19]); pick_idx[i] == -1 when no source
    maps to target i (subject must be skipped).
    """
    import mne
    from mne.channels import make_standard_montage

    mont = make_standard_montage("standard_1020")
    mont_pos = {k: np.array(v[:2], dtype=np.float64)
                for k, v in mont.get_positions()["ch_pos"].items()}

    def canon(n):
        n = n.replace("EEG", "").replace(" ", "").replace(".", "")
        return n.strip().capitalize().replace("Fp", "Fp")

    src_pos = {}
    for i, name in enumerate(chans):
        parts = [canon(p) for p in name.replace("EEG", "").split("-")]
        xs = [mont_pos[p] for p in parts if p in mont_pos]
        if xs:
            src_pos[i] = tuple(np.mean(xs, axis=0))

    pick_idx, have = [], []
    for tgt in CBRAMOD_19:
        tpos = mont_pos.get(tgt)
        if tpos is None or not src_pos:
            pick_idx.append(-1)
            have.append(False)
            continue
        best_i, best_d = -1, 1e9
        for i, p in src_pos.items():
            d = float(np.linalg.norm(tpos - np.array(p)))
            if d < best_d:
                best_d, best_i = d, i
        pick_idx.append(best_i)
        have.append(best_i >= 0)
    return pick_idx, have


def resample_linear(X, old, new):
    """Vectorized linear resample along last axis."""
    n_t = X.shape[-1]
    xp = np.linspace(0.0, 1.0, n_t)
    x = np.linspace(0.0, 1.0, int(round(new * n_t / old)))
    out = np.stack([np.interp(x, xp, X[i]) for i in range(X.shape[0])])
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/ophtha/tsadhd")
    ap.add_argument("--out", default="data/processed_unified/tsadhd.npz")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    total_trials, total_subj = 0, 0
    Xs, ys, groups = [], [], []
    group_counts = {}

    zips = sorted(glob.glob(os.path.join(args.data_dir, "EEG_*.zip")))
    print(f"{len(zips)} zips: {[os.path.basename(z) for z in zips]}", flush=True)

    for zp in zips:
        print(f"-- {os.path.basename(zp)}", flush=True)
        with zipfile.ZipFile(zp) as zf:
            names = zf.namelist()
            subj_dirs = sorted({"/".join(n.split("/")[:2])
                                for n in names if n.endswith(".json")})
            for sd in subj_dirs:
                parts = sd.split("/")
                subj_name = parts[-1]
                group = parts[-2]  # TS_ADHD/TS/ADHD/TDC
                meta_n = f"{sd}/subject_metadata.json"
                with zf.open(meta_n) as f:
                    md = json.load(f)
                chans = md.get("channels", [])
                pick_idx, have = pick_19_from_names(chans)
                if sum(have) != 19:
                    print(f"  {subj_name}: only {sum(have)}/19 channels mapped, skipping",
                          flush=True)
                    continue
                # trial jsons are trial_000.json ... use all matching
                trial_ns = sorted([n for n in names if n.startswith(sd + "/trial_") and n.endswith(".json")])
                if args.limit and total_subj >= args.limit:
                    break
                n_trial = 0
                for tn in trial_ns:
                    with zf.open(tn) as f:
                        tr = json.load(f)
                    eeg = np.asarray(tr["eeg"], dtype=np.float32)  # [32,160]
                    eeg = eeg[pick_idx]                             # [19,160]
                    eeg = resample_linear(eeg, 128, 200)            # [19,250] 1.25s
                    eeg = eeg[..., -200:]                           # keep 0..+1.0s epoch
                    Xs.append(eeg)
                    ys.append(int(tr.get("group_index", md.get("group_index", 0))))
                    groups.append(subj_name)
                    n_trial += 1
                total_trials += n_trial
                total_subj += 1
                group_counts.setdefault(group, 0)
                group_counts[group] += 1
                print(f"  {subj_name}: {n_trial} trials", flush=True)
        if args.limit and total_subj >= args.limit:
            break

    X = np.stack(Xs)   # [N,19,200]
    y = np.asarray(ys, dtype=np.int64)
    g = np.asarray(groups)
    print(f"total {total_subj} subjects, {len(y)} trials, shape {X.shape}, "
          f"groups {group_counts}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, x=X, y=y, groups=g)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
