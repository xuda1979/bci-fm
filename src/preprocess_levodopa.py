#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds003490 (Parkinson's levodopa ON/OFF).

50 subjects (25 PD, 25 CTL). Each PD subject recorded in two medication states
(ses-01 and ses-02, order randomised): participants.tsv columns sess1_Med /
sess2_Med hold "ON" vs "OFF". Only PD subjects have both states.

Task = levodopa ON (y=1) vs OFF (y=0) medication-state decoding from resting
EEG — a within-patient treatment-state task, a task *type* not covered by the
existing 20 disease tasks (the existing Parkinson task is PD-vs-CTL diagnosis).

Data files are EEGLAB .set (header) + .fdt (binary). We stream: for each PD
recording download the .set + .fdt, read with mne, extract the 19 canonical
channels, band-pass 1-40 Hz, decimate to 200 Hz, slice into 1-s windows,
z-score per window, accumulate, delete the raw files. Peak disk ~1 recording.

Output data/processed_unified/levodopa.npz:
  x[n,19,200] float16, y (0=OFF, 1=ON), groups (subject id)

Usage:
  python3 src/preprocess_levodopa.py [--out data/processed_unified/levodopa.npz]
      [--max-win-per-rec 300] [--workers 3]
"""
import argparse
import concurrent.futures as cf
import os
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from math import gcd

import numpy as np

warnings.filterwarnings("ignore")

BASE = "https://s3.amazonaws.com/openneuro.org/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
DS = "ds003490"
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


def load_med_map():
    """PD subject -> { 'ses-01': 'ON'|'OFF', 'ses-02': ... }. Only PD subjects."""
    url = f"{BASE}{DS}/participants.tsv"
    txt = urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45).read().decode("utf-8")
    lines = [l for l in txt.splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split("\t")]
    gi, m1i, m2i = hdr.index("Group"), hdr.index("sess1_Med"), hdr.index("sess2_Med")
    out = {}
    for line in lines[1:]:
        p = line.split("\t")
        if p[gi].strip().upper() != "PD":
            continue
        sub = p[0].strip()
        m1, m2 = p[m1i].strip().upper(), p[m2i].strip().upper()
        d = {}
        if m1 in ("ON", "OFF"):
            d["ses-01"] = m1
        if m2 in ("ON", "OFF"):
            d["ses-02"] = m2
        if len(d) == 2:
            out[sub] = d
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


def process_one(key, medmap, workdir, max_win):
    """key is the .set key; .fdt sits alongside."""
    import mne
    from mne.filter import filter_data
    from scipy.signal import resample_poly
    mne.set_log_level("ERROR")
    parts = key.split("/")            # ds003490/sub-XXX/ses-YY/eeg/<name>_eeg.set
    sub, ses = parts[1], parts[2]
    med = medmap.get(sub, {}).get(ses)
    if med is None:
        return None
    y = 1 if med == "ON" else 0
    tag = f"{sub}_{ses}"
    set_dst = os.path.join(workdir, tag + "_eeg.set")
    fdt_dst = set_dst[:-4] + ".fdt"   # mne resolves sibling .fdt by basename
    fdt_key = key[:-4] + ".fdt"
    try:
        if not download(BASE + key, set_dst):
            return ("fail-dl", tag)
        if not download(BASE + fdt_key, fdt_dst):
            return ("fail-dl", tag + ".fdt")
        raw = mne.io.read_raw_eeglab(set_dst, preload=True, verbose="ERROR")
        CANON_UP = {c.upper(): c for c in CANON}
        nm = {}
        for i, n in enumerate(raw.ch_names):
            up = n.upper().replace("EEG", "").strip()
            if up in CANON_UP and up not in nm:
                nm[up] = i
        if len(nm) < 19:
            return ("fail-ch", f"{tag} ({len(nm)}/19)")
        X = raw.get_data()[list(nm[c.upper()] for c in CANON)].astype(np.float64)
        X = filter_data(X, raw.info["sfreq"], l_freq=1.0, h_freq=40.0, verbose="ERROR")
        sf = int(raw.info["sfreq"])
        if sf != TARGET_SFREQ:
            g = gcd(sf, TARGET_SFREQ)
            X = resample_poly(X, TARGET_SFREQ // g, sf // g, axis=1)
        ns = int(TARGET_SFREQ * EPOCH_SEC)
        T = X.shape[1]
        n_win = T // ns
        if n_win < 5:
            return ("fail-win", f"{tag} ({n_win})")
        if max_win and n_win > max_win:
            idx = np.linspace(0, n_win - 1, max_win).astype(int)
        else:
            idx = np.arange(n_win)
        segs = []
        for i in idx:
            seg = X[:, i * ns:(i + 1) * ns]
            m = seg.mean(axis=1, keepdims=True)
            sd = seg.std(axis=1, keepdims=True) + 1e-8
            segs.append(((seg - m) / sd).astype(np.float16))
        W = np.stack(segs)  # [n,19,200]
        return ("ok", sub, y, W)
    except Exception as e:
        return ("fail", f"{tag} {str(e)[:80]}")
    finally:
        for f in (set_dst, set_dst + ".part", fdt_dst, fdt_dst + ".part"):
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed_unified/levodopa.npz")
    ap.add_argument("--workdir", default="data/raw/ds003490")
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)

    medmap = load_med_map()
    n_on = sum(v == "ON" for d in medmap.values() for v in d.values())
    n_off = sum(v == "OFF" for d in medmap.values() for v in d.values())
    print(f"PD subjects: {len(medmap)} | recordings ON={n_on} OFF={n_off}", flush=True)

    # Rest resting-state .set files, PD subjects only
    keys = [k for k, _ in iter_keys(DS + "/")
            if k.endswith("_task-Rest_eeg.set")
            and k.split("/")[1] in medmap]
    print(f"{len(keys)} PD resting recordings", flush=True)

    Xs, ys, gs = [], [], []
    stats = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, k, medmap, args.workdir, args.max_win_per_rec)
                for k in keys]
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
