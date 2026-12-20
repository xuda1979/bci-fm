#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds006777 (SFARI AVSRT autism EEG).

121 subjects, 64 EEG ch @ 512 Hz, ~879 s task EEG (AVSRT), CC0.
Groups (participants.tsv 'group'): TD 38 / ASD 55 / ASD SIBLING 28.

Binary task = ASD vs TD (siblings dropped), the cleanest disease diagnosis.

Disk is tight (~13 GB free vs 12 GB raw), so this STREAMS: for each subject
download the .bdf, read with mne, extract the 19 canonical channels, band-pass
1-40 Hz, slice into 1-s windows (200 samples @ 200 Hz), z-score per window,
accumulate, then delete the .bdf. Peak disk ~1 file (~100 MB).

Output data/processed_unified/autism.npz:
  x[n,19,200] float16, y (0=TD, 1=ASD), groups (subject id)

Usage:
  python3 src/preprocess_autism.py [--out data/processed_unified/autism.npz]
      [--max-win-per-subj 300] [--workers 3]
"""
import argparse
import concurrent.futures as cf
import os
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET

import numpy as np

warnings.filterwarnings("ignore")

BASE = "https://s3.amazonaws.com/openneuro.org/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
DS = "ds006777"
TARGET_SFREQ = 200
EPOCH_SEC = 1.0
CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def iter_keys(prefix):
    keys, token = [], None
    while True:
        url = f"{BASE}?list-type=2&max-keys=1000&prefix={prefix}"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        root = ET.fromstring(urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
            timeout=60).read())
        for c in root.findall("s:Contents", NS):
            keys.append((c.find("s:Key", NS).text, int(c.find("s:Size", NS).text)))
        mt = root.find("s:NextContinuationToken", NS)
        if mt is None or not mt.text:
            break
        token = mt.text
    return keys


def load_groups():
    """subject_id -> 'TD' | 'ASD' | 'ASD SIBLING'."""
    url = f"{BASE}{DS}/participants.tsv"
    txt = urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45).read().decode("utf-8")
    lines = [l for l in txt.splitlines() if l.strip()]
    hdr = lines[0].split("\t")
    gi = hdr.index("group")
    grp = {}
    for line in lines[1:]:
        p = line.split("\t")
        grp[p[0].strip()] = p[gi].strip()
    return grp


def download(url, dst):
    part = dst + ".part"
    for _ in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    url, headers={"User-Agent": "Mozilla/5.0"}), timeout=600) as r, \
                    open(part, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(part, dst)
            return True
        except Exception:
            if os.path.exists(part):
                os.remove(part)
    return False


def process_one(key, grp, workdir, max_win):
    import mne
    from mne.filter import filter_data
    mne.set_log_level("ERROR")
    sub = key.split("/")[1]  # keys look like "ds006777/sub-XXXX/eeg/..."; subject at index 1
    val = grp.get(sub)
    if val is None or val.upper().startswith("ASD SIBLING"):
        return None  # skip siblings / unlabeled
    y = 1 if val.upper() == "ASD" else 0
    dst = os.path.join(workdir, sub + ".bdf")
    try:
        if not download(BASE + key, dst):
            return ("fail-dl", sub)
        raw = mne.io.read_raw_bdf(dst, preload=True, verbose="ERROR")
        nm = {}
        for i, n in enumerate(raw.ch_names):
            if n in CANON and n not in nm:
                nm[n] = i
        if len(nm) < 19:
            return ("fail-ch", f"{sub} ({len(nm)}/19)")
        X = raw.get_data()[list(nm[c] for c in CANON)].astype(np.float64)
        X = filter_data(X, raw.info["sfreq"], l_freq=1.0, h_freq=40.0, verbose="ERROR")
        # decimate to 200 Hz
        from scipy.signal import resample_poly
        if raw.info["sfreq"] != TARGET_SFREQ:
            up, dn = 200, int(round(raw.info["sfreq"] / 200)) if raw.info["sfreq"] % 200 == 0 else (200, int(raw.info["sfreq"]))
            from math import gcd
            sf = int(raw.info["sfreq"])
            g = gcd(sf, TARGET_SFREQ)
            X = resample_poly(X, TARGET_SFREQ // g, sf // g, axis=1)
        ns = int(TARGET_SFREQ * EPOCH_SEC)
        T = X.shape[1]
        n_win = T // ns
        if n_win < 5:
            return ("fail-win", f"{sub} ({n_win})")
        if max_win and n_win > max_win:
            idx = np.linspace(0, n_win - 1, max_win).astype(int)
        else:
            idx = np.arange(n_win)
        W = X[:, idx * ns][:, :]  # not used; fall through to explicit slicing
        segs = []
        for i in idx:
            seg = X[:, i * ns:(i + 1) * ns]
            seg = X[:, i * ns:(i + 1) * ns]
            m = seg.mean(axis=1, keepdims=True)
            sd = seg.std(axis=1, keepdims=True) + 1e-8
            segs.append(((seg - m) / sd).astype(np.float16))
        W = np.stack(segs)  # [n,19,200]
        return ("ok", sub, y, W)
    except Exception as e:
        return ("fail", f"{sub} {str(e)[:80]}")
    finally:
        for f in (dst, dst + ".part"):
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed_unified/autism.npz")
    ap.add_argument("--workdir", default="data/raw/ds006777")
    ap.add_argument("--max-win-per-subj", type=int, default=300)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)

    grp = load_groups()
    print(f"participants: {len(grp)} | TD={sum(v=='TD' for v in grp.values())} "
          f"ASD={sum(v=='ASD' for v in grp.values())} "
          f"SIB={sum(v.upper().startswith('ASD SIB') for v in grp.values())}", flush=True)

    keys = [(k, s) for k, s in iter_keys(DS + "/") if k.endswith("_eeg.bdf")]
    print(f"{len(keys)} BDF files", flush=True)

    Xs, ys, gs = [], [], []
    stats = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, k, grp, args.workdir, args.max_win_per_subj): k
                for k, _ in keys}
        for n, fut in enumerate(cf.as_completed(futs), 1):
            r = fut.result()
            if r is None:
                stats["skip"] = stats.get("skip", 0) + 1
            elif r[0] == "ok":
                _, sub, y, W = r
                Xs.append(W)
                ys.extend([y] * len(W))
                gs.extend([sub] * len(W))
                stats["ok"] = stats.get("ok", 0) + 1
            else:
                stats[r[0]] = stats.get(r[0], 0) + 1
                print("  ", r[0], r[1], flush=True)
            if n % 15 == 0 or n == len(keys):
                print(f"  [{n}/{len(keys)}] {stats} windows={len(ys)}", flush=True)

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
