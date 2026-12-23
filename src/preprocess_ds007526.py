#!/usr/bin/env python3
"""Convert OpenNeuro ds007526 (PD resting + walking EEG, 144 subjects) to canonical.

ds007526: 144 subjects (116 PD, 28 HC), Bosch 64-ch cap @ 250 Hz, EEGLAB .set
(self-contained, no .fdt). Two paradigms per subject: task-rest and task-walk.
This script converts the RESTING paradigm into the canonical 19x200 format.

Task: PD (y=1) vs healthy control (y=0) from 1-s resting windows. The walking
files are a genuinely new *input type* (mobile EEG during locomotion) and can be
converted later with --task walk.

Canonical map: the 65 recorded channels (61 EEG + 4 EOG + VREF) contain all 19
10-20 sites directly (Fp1..O2), so no interpolation is needed.

Streaming download is handled by src/download_ds007526.py which caches .set
files under data/raw/ds007526/sub-XXX/eeg/. This script only reads local files,
so it is resumable and can run on a partial download (it simply converts what is
present).

Output data/processed_unified/pd7526.npz:
  x[n,19,200] float16, y (0=HC, 1=PD), groups (sub-XXX)

Usage:
  python3 src/preprocess_ds007526.py [--task rest|walk]
      [--out data/processed_unified/pd7526.npz] [--max-win-per-rec 300]
"""
import argparse
import glob
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

RAW = "data/raw/ds007526"
TARGET_SFREQ = 200
EPOCH_SEC = 1.0
CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
# Bosch 64-ch montage lacks a midline Cz; synthesize it as the mean of its
# spatial neighbors (available in this cap) so all 19 canonical sites exist.
SYNTH = {"Cz": ["C1", "C2", "FCz", "CP1", "CP2", "Fz", "Pz"]}


def load_group_map(path="/tmp/ds7526.pts.tsv"):
    """participant_id -> y (1 PD, 0 HC)."""
    if not os.path.exists(path):
        path = os.path.join(RAW, "participants.tsv")
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split("\t")]
    pi, gi = hdr.index("participant_id"), hdr.index("group")
    for line in lines[1:]:
        p = line.split("\t")
        g = p[gi].strip().upper()
        if g == "PD":
            out[p[pi].strip()] = 1
        elif g == "HC":
            out[p[pi].strip()] = 0
    return out


def process_one(set_path, y, max_win):
    import mne
    from scipy.signal import resample_poly, butter, sosfiltfilt
    from math import gcd
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
    sf = float(raw.info["sfreq"])
    # canonical index map (direct channel names)
    idx = {}
    for i, n in enumerate(raw.ch_names):
        if n in CANON and n not in idx:
            idx[n] = i
    # synthesize any missing canonical sites from available neighbors
    missing = [c for c in CANON if c not in idx]
    synth_spec = {}
    for c in missing:
        nbrs = [n for n in SYNTH.get(c, []) if n in raw.ch_names]
        if not nbrs:
            return ("fail-ch", f"{set_path} (missing {c}, no neighbors)")
        synth_spec[c] = nbrs
    picks = [idx[c] for c in CANON if c in idx]
    chans = [c for c in CANON if c in idx]
    data = raw.get_data(picks=picks).astype(np.float64)
    if synth_spec:
        raw_all = raw.get_data().astype(np.float64)
        pos = {n: i for i, n in enumerate(raw.ch_names)}
        synth_arrays = {c: raw_all[[pos[n] for n in ns]].mean(0)
                        for c, ns in synth_spec.items()}
        # rebuild full 19-ch stack in canonical order
        full = np.empty((len(CANON), data.shape[1]), dtype=np.float64)
        di = 0
        for j, c in enumerate(CANON):
            if c in synth_arrays:
                full[j] = synth_arrays[c]
            else:
                full[j] = data[di]
                di += 1
        data = full
    sos = butter(4, [1.0, min(40.0, sf / 2 - 1)], btype="bandpass",
                 fs=sf, output="sos")
    data = sosfiltfilt(sos, data, axis=1)
    sfi = int(round(sf))
    if sfi != TARGET_SFREQ:
        g = gcd(sfi, TARGET_SFREQ)
        data = resample_poly(data, TARGET_SFREQ // g, sfi // g, axis=1)
    ns = int(TARGET_SFREQ * EPOCH_SEC)
    n_win = data.shape[1] // ns
    if n_win < 5:
        return ("fail-win", f"{set_path} ({n_win})")
    pick = (np.linspace(0, n_win - 1, max_win).astype(int)
            if max_win and n_win > max_win else np.arange(n_win))
    segs = []
    for i in pick:
        seg = data[:, i * ns:(i + 1) * ns]
        m = seg.mean(axis=1, keepdims=True)
        sd = seg.std(axis=1, keepdims=True) + 1e-8
        segs.append(((seg - m) / sd).astype(np.float16))
    return ("ok", np.stack(segs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="rest", choices=["rest", "walk"])
    ap.add_argument("--out", default="data/processed_unified/pd7526.npz")
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    args = ap.parse_args()

    gmap = load_group_map()
    npos = sum(v == 1 for v in gmap.values())
    nneg = sum(v == 0 for v in gmap.values())
    print(f"label map: {len(gmap)} subj (PD={npos} HC={nneg})", flush=True)

    pat = os.path.join(RAW, "**", "sub-*", "eeg", f"sub-*_task-{args.task}_eeg.set")
    # dedupe per subject, keeping the largest file (stale/truncated dupes lose)
    best = {}
    for fp in glob.glob(pat, recursive=True):
        sub = os.path.basename(fp).split("_")[0]
        sz = os.path.getsize(fp)
        if sub not in best or sz > best[sub][1]:
            best[sub] = (fp, sz)
    files = [fp for fp, _ in sorted(best.values())]
    print(f"{len(files)} local {args.task} .set files", flush=True)

    Xs, ys, gs, stats = [], [], [], {}
    for n, fp in enumerate(files, 1):
        sub = os.path.basename(fp).split("_")[0]
        y = gmap.get(sub)
        if y is None:
            stats["skip"] = stats.get("skip", 0) + 1
            continue
        try:
            r = process_one(fp, y, args.max_win_per_rec)
        except Exception as e:  # truncated/in-progress download
            r = ("fail-read", f"{fp} ({type(e).__name__})")
        if r[0] == "ok":
            W = r[1]
            Xs.append(W)
            ys.extend([y] * len(W))
            gs.extend([sub] * len(W))
            stats["ok"] = stats.get("ok", 0) + 1
        else:
            stats[r[0]] = stats.get(r[0], 0) + 1
            print("  ", r[0], r[1], flush=True)
        if n % 10 == 0 or n == len(files):
            print(f"  [{n}/{len(files)}] {stats} windows={len(ys)}", flush=True)

    if not Xs:
        print("ERROR: no windows", flush=True)
        return 1
    X = np.concatenate(Xs)
    y = np.asarray(ys, dtype=np.int64)
    g = np.asarray(gs)
    print(f"out {args.out}: x={X.shape} y={np.bincount(y).tolist()} "
          f"subjects={len(np.unique(g))}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, x=X, y=y, groups=g)
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
