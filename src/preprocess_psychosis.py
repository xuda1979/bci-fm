#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds003944 (First Episode Psychosis vs Control).

82 subjects (50 first-episode psychosis, 32 healthy control) resting EEG
(eyes-open fixation, 306 s @ 1000 Hz, 64 channels, Elekta Vectorview).
CC0. Task = psychosis diagnosis (y=1) vs control (y=0) from 1-s resting windows
— a NEW disease category distinct from the existing ds004000 task-state
schizophrenia task (this is resting-state first-episode psychosis).

Files are BrainVision: sub-XXX/eeg/sub-XXX_task-Rest_eeg.vhdr + .eeg. There is
NO .vmrk, so we parse the ASCII .vhdr (VECTORIZED IEEE_FLOAT_32) and read the
raw binary directly. Channel labels in the .vhdr are generic EEG001..EEG064;
the real 10-20 names live in ..._channels.tsv in the same order.

Streaming: per recording download vhdr + eeg + channels.tsv, extract the 19
canonical channels, band-pass 1-40 Hz, decimate to 200 Hz, slice into 1-s
windows, z-score per window, accumulate, delete raw. Peak disk ~1 rec/worker.

Output data/processed_unified/psychosis.npz:
  x[n,19,200] float16, y (0=Control, 1=Psychosis), groups (subject id)

Usage:
  python3 src/preprocess_psychosis.py [--out data/processed_unified/psychosis.npz]
      [--max-win-per-rec 300] [--workers 2]
"""
import argparse
import concurrent.futures as cf
import os
import re
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from math import gcd

import numpy as np

warnings.filterwarnings("ignore")

BASE = "https://s3.amazonaws.com/openneuro.org/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
DS = "ds003944"
TARGET_SFREQ = 200
EPOCH_SEC = 1.0
CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def iter_keys(prefix):
    keys, token = [], None
    while True:
        url = f"{BASE}?list-type=2&max-keys=1000&prefix={prefix}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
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


def load_group_map():
    """subject id (sub-XXXX) -> y (1 psychosis, 0 control)."""
    url = f"{BASE}{DS}/participants.tsv"
    txt = urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45).read().decode("utf-8")
    lines = [l for l in txt.splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split("\t")]
    pi, ti = hdr.index("participant_id"), hdr.index("type")
    out = {}
    for line in lines[1:]:
        p = line.split("\t")
        sub = p[pi].strip()
        t = p[ti].strip().lower()
        if "control" in t:
            out[sub] = 0
        elif "psychosis" in t or "schizo" in t:
            out[sub] = 1
    return out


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


def parse_vhdr(path):
    with open(path, "r", encoding="latin-1") as f:
        txt = f.read()
    def get(pat, default=None):
        m = re.search(pat, txt)
        return m.group(1).strip() if m else default
    n_ch = int(get(r"NumberOfChannels=(\d+)"))
    n_pts = int(get(r"DataPoints=(\d+)"))
    si_us = float(get(r"SamplingInterval=([\d.]+)"))
    sfreq = 1e6 / si_us
    data_file = get(r"DataFile=(\S+)")
    orient = get(r"DataOrientation=(\w+)", "MULTIPLEXED")
    fmt = get(r"BinaryFormat=(\w+)", "IEEE_FLOAT_32")
    return dict(n_ch=n_ch, n_pts=n_pts, sfreq=sfreq, data_file=data_file,
                orient=orient, fmt=fmt)


def read_channels(base_key):
    """Return list of real channel names in file order from channels.tsv."""
    url = BASE + base_key.rsplit("_eeg.vhdr", 1)[0] + "_channels.tsv"
    txt = urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45).read().decode("utf-8")
    lines = [l for l in txt.splitlines() if l.strip()]
    names = []
    for line in lines[1:]:
        parts = line.split("\t")
        n = parts[0].strip()
        if n.lower() == "name":
            continue
        names.append(n)
    return names


def process_one(key, gmap, workdir, max_win):
    from scipy.signal import resample_poly, butter, sosfiltfilt
    parts = key.split("/")           # ds003944/sub-XXX/eeg/sub-XXX_task-Rest_eeg.vhdr
    sub = parts[1]
    y = gmap.get(sub)
    if y is None:
        return ("skip", sub)
    vhdr_dst = os.path.join(workdir, sub + "_vhdr.txt")
    eeg_dst = os.path.join(workdir, sub + "_eeg.bin")
    try:
        if not download(BASE + key, vhdr_dst):
            return ("fail-dl", sub + ".vhdr")
        info = parse_vhdr(vhdr_dst)
        eeg_key = key[:-5] + ".eeg"     # ..._eeg.vhdr -> ..._eeg.eeg
        if not download(BASE + eeg_key, eeg_dst):
            return ("fail-dl", sub + ".eeg")
        names = read_channels(key)
        if len(names) != info["n_ch"]:
            return ("fail-ch", f"{sub} ({len(names)} names vs {info['n_ch']} ch)")
        # canonical index map
        canon_up = {c.upper(): c for c in CANON}
        idx = {}
        for i, n in enumerate(names):
            up = n.upper().replace("EEG", "").strip()
            if up in canon_up and up not in idx:
                idx[up] = i
        if len(idx) < 19:
            return ("fail-ch", f"{sub} ({len(idx)}/19)")
        n_ch, n_pts = info["n_ch"], info["n_pts"]
        buf = np.fromfile(eeg_dst, dtype=np.float32)
        if buf.size < n_ch * n_pts:
            return ("fail-size", f"{sub} ({buf.size} vs {n_ch*n_pts})")
        buf = buf[:n_ch * n_pts]
        if info["orient"].upper().startswith("VECTOR"):
            data = buf.reshape(n_ch, n_pts)         # ch-major
        else:
            data = buf.reshape(n_pts, n_ch).T       # sample-major
        X = data[list(idx[c.upper()] for c in CANON)].astype(np.float64)
        sf = info["sfreq"]
        # band-pass 1-40 Hz
        sos = butter(4, [1.0, min(40.0, sf / 2 - 1)], btype="bandpass",
                     fs=sf, output="sos")
        X = sosfiltfilt(sos, X, axis=1)
        sfi = int(round(sf))
        if sfi != TARGET_SFREQ:
            g = gcd(sfi, TARGET_SFREQ)
            X = resample_poly(X, TARGET_SFREQ // g, sfi // g, axis=1)
        ns = int(TARGET_SFREQ * EPOCH_SEC)
        n_win = X.shape[1] // ns
        if n_win < 5:
            return ("fail-win", f"{sub} ({n_win})")
        if max_win and n_win > max_win:
            pick = np.linspace(0, n_win - 1, max_win).astype(int)
        else:
            pick = np.arange(n_win)
        segs = []
        for i in pick:
            seg = X[:, i * ns:(i + 1) * ns]
            m = seg.mean(axis=1, keepdims=True)
            sd = seg.std(axis=1, keepdims=True) + 1e-8
            segs.append(((seg - m) / sd).astype(np.float16))
        return ("ok", sub, y, np.stack(segs))
    except Exception as e:
        return ("fail", f"{sub} {str(e)[:80]}")
    finally:
        for f in (vhdr_dst, vhdr_dst + ".part", eeg_dst, eeg_dst + ".part"):
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed_unified/psychosis.npz")
    ap.add_argument("--workdir", default="data/raw/ds003944")
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)

    gmap = load_group_map()
    n_pos = sum(v == 1 for v in gmap.values())
    n_neg = sum(v == 0 for v in gmap.values())
    print(f"subjects: {len(gmap)} | Psychosis={n_pos} Control={n_neg}", flush=True)

    keys = [k for k, _ in iter_keys(DS + "/")
            if k.endswith("_task-Rest_eeg.vhdr") and k.split("/")[1] in gmap]
    print(f"{len(keys)} resting recordings", flush=True)

    Xs, ys, gs = [], [], []
    stats = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, k, gmap, args.workdir, args.max_win_per_rec)
                for k in keys]
        for n, fut in enumerate(cf.as_completed(futs), 1):
            r = fut.result()
            if r[0] == "ok":
                _, sub, y, W = r
                Xs.append(W)
                ys.extend([y] * len(W))
                gs.extend([sub] * len(W))
                stats["ok"] = stats.get("ok", 0) + 1
            else:
                stats[r[0]] = stats.get(r[0], 0) + 1
                print("  ", r[0], r[1], flush=True)
            if n % 10 == 0 or n == len(keys):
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
