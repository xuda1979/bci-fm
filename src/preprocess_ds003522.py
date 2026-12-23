#!/usr/bin/env python3
"""Stream-convert OpenNeuro ds003522 (TBI auditory oddball, 96 subjects).

ds003522: 96 subjects, 64-ch EEG @ 500 Hz, EEGLAB .set + .fdt, ~128 MB/subject.
Group in participants.tsv: 0 = control (44), 1 = subacute mTBI (27),
2 = chronic TBI (25).

Disk here is tight (~11 GiB free) and the full 96-subject raw set is ~12 GB, so
this script *streams*: for each subject it downloads the .set/.fdt via the
chunked-range curl fetcher (proxy resets each connection after a few MB; 4 MiB
ranges with per-chunk retry converge), converts to canonical windows, then
deletes the raw files. Peak disk = one subject (~128 MB).

All 19 canonical 10-20 sites are recorded directly (Fp1..O2) so no interpolation.

Two labelling modes:
  --binary : control (0) vs any TBI (1)            [default]
  --3class : control (0) / subacute (1) / chronic (2)

Output data/processed_unified/tbi3522.npz: x[n,19,200] float16, y, groups.
"""
import argparse
import os
import socket
import subprocess
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

HOST = "s3.us-east-1.amazonaws.com"
BASE = "https://s3.us-east-1.amazonaws.com/openneuro.org/"
TARGET_SFREQ = 200
EPOCH_SEC = 1.0
TASK = "ThreeStimAuditoryOddball"
CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
CHUNK = 4 << 20
_PIN = {}


def resolve_pin():
    if HOST in _PIN:
        return _PIN[HOST]
    for a in range(6):
        try:
            ip = socket.gethostbyname(HOST)
            _PIN[HOST] = ip
            return ip
        except Exception:
            time.sleep(2 + a)
    return None


def pin_args():
    ip = resolve_pin()
    return ["--resolve", f"{HOST}:443:{ip}"] if ip else []


def curl_size(key):
    p = subprocess.run(["curl", "-skIL", "--max-time", "60"] + pin_args()
                       + [BASE + key], capture_output=True, text=True)
    cls = [ln.split(":", 1)[1].strip() for ln in p.stdout.splitlines()
           if ln.lower().startswith("content-length:")]
    num = [c for c in cls if c.isdigit()]
    if p.returncode == 0 and num:
        return int(num[-1])
    return None


def fetch(key, dest, total):
    """Chunked-range download; returns True if dest reached total bytes.

    Loops until the file is complete (not a fixed attempt count): each 4 MiB
    range survives a fresh connection, so a ~128 MB .fdt needs ~32 chunks plus
    slack for proxy resets. A stall counter aborts only if no bytes arrive
    across many consecutive attempts.
    """
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if total and have >= total:
        return True
    stall = 0
    while True:
        start = os.path.getsize(dest) if os.path.exists(dest) else 0
        if total and start >= total:
            return True
        if total and start > total:  # over-size -> truncate
            with open(dest, "r+b") as f:
                f.truncate(total)
            return True
        end = min(start + CHUNK - 1, (total - 1) if total else start + CHUNK - 1)
        p = subprocess.run(
            ["curl", "-skL", "--max-time", "120"] + pin_args()
            + ["-r", f"{start}-{end}", BASE + key],
            capture_output=True)
        if p.returncode == 0 and p.stdout:
            with open(dest, "ab") as f:
                f.write(p.stdout)
        grown = (os.path.getsize(dest) if os.path.exists(dest) else 0) - start
        stall = 0 if grown > 0 else stall + 1
        if stall >= 40:
            print(f"  fetch stall {key} at {start}/{total}", flush=True)
            return False
        if grown == 0:
            time.sleep(0.5)


def load_groups(path="data/raw/ds003522/participants.tsv"):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split("\t")]
    pi, gi = hdr.index("participant_id"), hdr.index("Group")
    for line in lines[1:]:
        p = line.split("\t")
        out[p[pi].strip()] = int(float(p[gi]))
    return out


def process_one(set_path, g3, mode, max_win):
    import mne
    from scipy.signal import resample_poly, butter, sosfiltfilt
    from math import gcd
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
    sf = float(raw.info["sfreq"])
    idx = {}
    for i, n in enumerate(raw.ch_names):
        if n in CANON and n not in idx:
            idx[n] = i
    missing = [c for c in CANON if c not in idx]
    if missing:
        return ("fail-ch", f"{set_path} missing {missing}")
    data = raw.get_data(picks=[idx[c] for c in CANON]).astype(np.float64)
    sos = butter(4, [1.0, min(40.0, sf / 2 - 1)], btype="bandpass", fs=sf,
                 output="sos")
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
    y = g3 if mode == "3class" else (0 if g3 == 0 else 1)
    return ("ok", np.stack(segs), y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="binary", choices=["binary", "3class"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-win", type=int, default=300)
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args()
    out = args.out or ("data/processed_unified/tbi3522"
                       + ("_3c" if args.mode == "3class" else "") + ".npz")

    rawdir = "data/raw/ds003522"
    os.makedirs(rawdir, exist_ok=True)
    gm = load_groups()
    subs = sorted(gm)
    print(f"{len(subs)} subjects, mode={args.mode}", flush=True)

    Xs, ys, gs, stats = [], [], [], {}
    for n, sub in enumerate(subs, 1):
        base = f"ds003522/{sub}/ses-01/eeg/{sub}_ses-01_task-{TASK}_eeg"
        subdir = os.path.join(rawdir, sub)
        os.makedirs(subdir, exist_ok=True)
        setp = os.path.join(subdir, os.path.basename(base) + ".set")
        fdtp = os.path.join(subdir, os.path.basename(base) + ".fdt")
        try:
            sz_set = curl_size(base + ".set")
            sz_fdt = curl_size(base + ".fdt")
            if not sz_set or not sz_fdt:
                stats["missing"] = stats.get("missing", 0) + 1
                print(f"  {sub}: missing set/fdt", flush=True)
                continue
            ok = fetch(base + ".set", setp, sz_set) and fetch(base + ".fdt", fdtp, sz_fdt)
            if not ok:
                stats["dl-fail"] = stats.get("dl-fail", 0) + 1
                print(f"  {sub}: download incomplete", flush=True)
                continue
            r = process_one(setp, gm[sub], args.mode, args.max_win)
        except Exception as e:
            r = ("fail", f"{sub} ({type(e).__name__}: {e})")
        finally:
            if not args.keep_raw:
                for f in (setp, fdtp):
                    try:
                        os.remove(f)
                    except OSError:
                        pass
        if r[0] == "ok":
            Xs.append(r[1])
            ys.extend([r[2]] * len(r[1]))
            gs.extend([sub] * len(r[1]))
            stats["ok"] = stats.get("ok", 0) + 1
        else:
            stats[r[0]] = stats.get(r[0], 0) + 1
            print("  ", r[0], r[1], flush=True)
        if n % 5 == 0 or n == len(subs):
            print(f"  [{n}/{len(subs)}] {stats} win={len(ys)}", flush=True)

    if not Xs:
        print("ERROR: no windows", flush=True)
        return 1
    X = np.concatenate(Xs)
    y = np.asarray(ys, dtype=np.int64)
    g = np.asarray(gs)
    print(f"out {out}: x={X.shape} y={np.bincount(y).tolist()} "
          f"subj={len(np.unique(g))}", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, x=X, y=y, groups=g)
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
