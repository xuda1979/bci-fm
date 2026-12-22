#!/usr/bin/env python3
"""Preprocess OpenNeuro ds008851 (alcohol cue-reactivity, 8-ch wearable EEG).

Task #34: alcohol use disorder (AUD) vs healthy control 2-class from a sparse
8-channel dry-electrode consumer headset (Neuphony FlexCap, 250 Hz). This is a
deliberately *low-density* input regime: the pipeline maps the 8 recorded
electrodes geometrically onto the canonical 19-channel CBraMod layout and
zero-fills the 11 unmatched channels, so the same frozen backbone is exercised
on wearable-grade hardware.

Data: 60 subjects (30 Alcohol_Dependent / 30 Healthy_Control), 3 sessions each,
~116 s of an audiovisual cue-reactivity sequence per session. Sub-01..03 are the
first cohort; labels in participants.tsv.

Pipeline (mirrors preprocess_ds008003.py):
  - EDF -> MNE raw, pick the 8 EEG channels, bandpass 1-40 Hz
  - resample_poly 250 -> 200 Hz (5/4)
  - 1 s windows (200 samples @ 200 Hz), hop 0.5 s
  - geometric mapping of the 8 recorded electrodes -> canonical 19; unmatched
    channels zero-filled (real channels only used for artifact rejection)
  - per-window z-score on real channels; float16
  - cap 900 windows/subject (evenly spaced); resume-safe per-subject cache

Output: data/processed_unified/aud_alcohol.npz {x, y, groups};
        Healthy_Control=0, Alcohol_Dependent=1
"""
import argparse
import csv
import os
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

S3 = "https://s3.amazonaws.com/openneuro.org/"
BASE = "ds008851"
RAW = "logs/ds008851/rawcache"
WCACHE = "logs/ds008851/wincache"
OUT_NPZ = "data/processed_unified/aud_alcohol.npz"

CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4",
         "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]

SESSIONS = ["ses-01", "ses-02", "ses-03"]
SFREQ_OUT = 200
WIN = 200       # 1 s @ 200 Hz
HOP = 100       # 0.5 s
CAP = 900       # windows / subject
AMP_REJECT_UV = 2000.0

_POS19 = None


def pos19():
    global _POS19
    if _POS19 is None:
        import mne
        mne.set_log_level("ERROR")
        mont = mne.channels.make_standard_montage("standard_1005")
        pos = mont.get_positions()["ch_pos"]
        C = np.array([pos[c] for c in CANON])
        _POS19 = C / np.linalg.norm(C, axis=1, keepdims=True)
    return _POS19


def geom_map(rec_chs):
    """For each recorded channel, nearest canonical channel index (greedy,
    unique assignment). Returns dict canon_idx -> rec_idx and the set of
    canonical indices that are filled by real data."""
    import mne
    mne.set_log_level("ERROR")
    mont = mne.channels.make_standard_montage("standard_1005")
    pos = mont.get_positions()["ch_pos"]
    P = pos19()
    R = np.array([pos[c] for c in rec_chs])
    R = R / np.linalg.norm(R, axis=1, keepdims=True)
    d = ((R[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    mapping = {}
    used = set()
    for ri in range(len(rec_chs)):
        order = np.argsort(d[ri])
        for cj in order:
            if cj not in used:
                mapping[int(cj)] = ri
                used.add(int(cj))
                break
    return mapping


def load_labels():
    path = os.path.join(os.path.dirname(RAW), "participants.tsv")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(f"{S3}{BASE}/participants.tsv", path)
    lab = {}
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            g = row["group"].strip()
            lab[row["participant_id"]] = (1 if g == "Alcohol_Dependent" else 0)
    return lab


def download(sub, ses):
    rel = f"{BASE}/{sub}/{ses}/eeg/{sub}_{ses}_task-cuereactivity_eeg.edf"
    dst = os.path.join(RAW, os.path.basename(rel))
    if not os.path.exists(dst) or os.path.getsize(dst) < 1000:
        os.makedirs(RAW, exist_ok=True)
        urllib.request.urlretrieve(S3 + rel, dst + ".part")
        os.replace(dst + ".part", dst)
    return dst


def windows_from_raw(path, mapping):
    import mne
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    sf = raw.info["sfreq"]
    rec_chs = list(raw.ch_names)
    data = raw.get_data().astype(np.float32)  # (8, T)
    # bandpass 1-40
    sos = butter(4, [1.0, 40.0], btype="band", fs=sf, output="sos")
    data = sosfiltfilt(sos, data, axis=1)
    # resample 250 -> 200
    if abs(sf - SFREQ_OUT) > 1e-3:
        from math import gcd
        up = SFREQ_OUT
        down = int(round(sf))
        g = gcd(up, down)
        data = resample_poly(data, up // g, down // g, axis=1)
    n = data.shape[1]
    starts = list(range(0, n - WIN + 1, HOP))
    rec = np.stack([data[:, s:s + WIN] for s in starts])  # (N, 8, WIN)
    # artifact rejection on real channels
    ptp = rec.max(2) - rec.min(2)  # (N, 8) in uV? EDF already in V -> convert
    # MNE EDF returns volts; convert to uV
    ptp_uv = ptp * 1e6
    keep = (ptp_uv < AMP_REJECT_UV).all(1) & (ptp_uv > 1e-3).all(1)
    rec = rec[keep]
    # build canonical 19
    out = np.zeros((rec.shape[0], len(CANON), WIN), dtype=np.float32)
    real = np.zeros(len(CANON), dtype=bool)
    for cj, ri in mapping.items():
        out[:, cj, :] = rec[:, ri, :]
        real[cj] = True
    # per-window z-score on real channels only; zeros stay zero
    mu = out[:, real, :].mean(2, keepdims=True)
    sd = out[:, real, :].std(2, keepdims=True) + 1e-6
    out[:, real, :] = (out[:, real, :] - mu) / sd
    return out.astype(np.float16), real


def process_subject(sub):
    outp = os.path.join(WCACHE, f"w{sub}.npz")
    if os.path.exists(outp):
        try:
            z = np.load(outp)
            return outp, int(z["n"])
        except Exception:
            pass
    os.makedirs(WCACHE, exist_ok=True)
    # probe first session to learn channel order/mapping
    p0 = download(sub, SESSIONS[0])
    import mne
    mne.set_log_level("ERROR")
    probe = mne.io.read_raw_edf(p0, preload=False, verbose="ERROR")
    mapping = geom_map(list(probe.ch_names))
    chunks = []
    for ses in SESSIONS:
        try:
            p = download(sub, ses)
            w, _ = windows_from_raw(p, mapping)
            chunks.append(w)
        except Exception as e:
            print(f"  {sub} {ses} skip: {e}", flush=True)
    if not chunks:
        return None, 0
    W = np.concatenate(chunks, 0)
    if len(W) > CAP:
        idx = np.linspace(0, len(W) - 1, CAP).astype(int)
        W = W[idx]
    np.savez_compressed(outp, x=W, n=len(W))
    return outp, len(W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    labels = load_labels()
    subs = list(labels.keys())
    if args.limit:
        subs = subs[:args.limit]
    print(f"{len(subs)} subjects, {sum(labels.values())} AUD", flush=True)

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(process_subject, subs):
            results.append(r)
    X, Y, G = [], [], []
    for sub, (path, n) in zip(subs, results):
        if path is None or n == 0:
            print(f"  {sub}: EMPTY", flush=True)
            continue
        z = np.load(path)
        X.append(z["x"])
        Y.append(np.full(n, labels[sub], dtype=np.int64))
        G.append(np.array([sub] * n))
    if not X:
        print("no data"); return
    X = np.concatenate(X, 0)
    Y = np.concatenate(Y, 0)
    G = np.concatenate(G, 0)
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez_compressed(OUT_NPZ, x=X, y=Y, groups=G)
    print(f"saved {OUT_NPZ}: x{X.shape} classes {np.bincount(Y).tolist()} "
          f"subjects {len(set(G.tolist()))} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
