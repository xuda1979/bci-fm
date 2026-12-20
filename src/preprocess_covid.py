"""Preprocess OpenNeuro ds009198 (COVID-19 survivors vs controls resting EEG).

173 subjects (87 Covid / 86 Control) x ~8 min eyes-closed resting EEG,
recorded at 200 Hz with a standard 10-20 montage (19 EEG channels: T3->T7,
T4->T8, T5->P7, T6->P8 renames only, 19/19 CBraMod match).

Protocol (same as preprocess_tsadhd.py / unified pipeline):
  - read EDF, keep the 19 EEG channels, rename to the CBraMod canonical names
  - band-pass 1-40 Hz
  - slice into 1-s non-overlapping windows (trial = resting 1s segment,
    200 samples @ 200 Hz = CBraMod n_times=200)
  - z-score each window
  - output data/processed_unified/covid.npz: x[n,19,200] float16,
    y (0=Control, 1=Covid), groups (subject ids) for grouped CV

Usage:
  python3 src/preprocess_covid.py [--edf-root data/raw/ds009198] [--out data/processed_unified/covid.npz]
"""
import argparse
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

KEEP_CH = 19
TARGET_SFREQ = 200
EPOCH_SEC = 1.0  # 1 s window = 200 samples @ 200 Hz = CBraMod n_times=200

# CBraMod canonical 19 channels (order fixed)
CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
# ds009198 EDF labels -> canonical (T3/T4/T5/T6 are old 10-20 names)
RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8",
          "FZ": "Fz", "CZ": "Cz", "PZ": "Pz", "FP1": "Fp1", "FP2": "Fp2"}

PARTICIPANTS = "data/raw/ds009198/participants.tsv"


def canon_name(n):
    n = n.strip().upper().replace("EEG ", "").replace("-REF", "")
    return RENAME.get(n, n)


def build_name_map(ch_names):
    """Return {canon: index} for channels present in the EDF."""
    m = {}
    for i, n in enumerate(ch_names):
        c = canon_name(n)
        if c in CANON and c not in m:
            m[c] = i
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edf-root", default="data/raw/ds009198")
    ap.add_argument("--out", default="data/processed_unified/covid.npz")
    ap.add_argument("--epoch-sec", type=float, default=EPOCH_SEC)
    args = ap.parse_args()

    # parse participants.tsv -> {sub: group}
    grp = {}
    with open(PARTICIPANTS) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        ci = {c: i for i, c in enumerate(hdr)}
        gcol = "covid_status" if "covid_status" in ci else ("group" if "group" in ci else None)
        if gcol is None:
            # fall back to first non-id column
            gcol = hdr[1]
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            sub = parts[0].strip()
            val = parts[ci.get(gcol, 1)].strip().lower()
            grp[sub] = val
    print(f"participants: {len(grp)} (Covid={sum(1 for v in grp.values() if 'covid' in v)}, "
          f"Control={sum(1 for v in grp.values() if 'covid' not in v)})", flush=True)

    import mne
    from mne.filter import filter_data

    files = sorted(f for f in os.listdir(args.edf_root) if f.endswith(".edf"))
    print(f"{len(files)} EDF files", flush=True)
    if len(files) < 150:
        print("WARN: fewer EDFs than the 173 expected — download may be incomplete "
              "(rerun scripts/dl_ds009198.py to resume).", flush=True)

    Xs, ys, gs = [], [], []
    n_samples_target = int(TARGET_SFREQ * args.epoch_sec)
    n_ok = n_skip = 0

    for fi, fn in enumerate(files, 1):
        # EDF filename "sub-CUCOVXXX_task-COVID_eeg.edf" -> subject id "sub-CUCOVXXX"
        sub = fn.split("_")[0] if fn.startswith("sub-") else fn[:-4]
        val = grp.get(sub, "").lower()
        if "covid" in val:
            y = 1
        elif val:
            y = 0
        else:
            print(f"  skip {sub}: no group label", flush=True)
            n_skip += 1
            continue
        raw = mne.io.read_raw_edf(os.path.join(args.edf_root, fn), preload=True,
                                  verbose="ERROR")
        if raw.info["sfreq"] != TARGET_SFREQ:
            print(f"  skip {sub}: sfreq={raw.info['sfreq']} != {TARGET_SFREQ}", flush=True)
            n_skip += 1
            continue
        nm = build_name_map(raw.ch_names)
        miss = [c for c in CANON if c not in nm]
        if miss:
            print(f"  skip {sub}: missing {miss}", flush=True)
            n_skip += 1
            continue
        X = raw.get_data()[list(nm[c] for c in CANON)].astype(np.float64) * 1e6  # to µV
        X = filter_data(X, TARGET_SFREQ, l_freq=1.0, h_freq=40.0, verbose="ERROR")
        # slice into 1-s windows (200 samples)
        T = X.shape[1]
        n_win = T // n_samples_target
        if n_win < 5:
            print(f"  skip {sub}: only {n_win} windows from {T} samples", flush=True)
            n_skip += 1
            continue
        W = X[:, : n_win * n_samples_target].reshape(KEEP_CH, n_win, n_samples_target)
        # z-score per window per channel
        m = W.mean(axis=2, keepdims=True)
        sd = W.std(axis=2, keepdims=True) + 1e-8
        W = (W - m) / sd
        Xs.append(W.transpose(1, 0, 2).astype(np.float16))
        ys.extend([y] * n_win)
        gs.extend([sub] * n_win)  # subject-level groups: windows of one subject stay together in CV
        n_ok += 1
        if fi % 30 == 0 or fi == len(files):
            print(f"  [{fi}/{len(files)}] ok={n_ok} skip={n_skip} windows={len(ys)}", flush=True)

    if not Xs:
        print("ERROR: no windows produced", flush=True)
        return 1
    X = np.concatenate(Xs)
    y = np.asarray(ys, dtype=np.int64)
    g = np.asarray(gs)
    bc = np.bincount(y)
    print(f"out {args.out}: x={X.shape} y={bc.tolist()} groups={len(np.unique(g))} "
          f"(subject-trials, not subjects) ok_subj={n_ok}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, x=X, y=y, groups=g)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
