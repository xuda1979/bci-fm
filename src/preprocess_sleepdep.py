#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds004902 (sleep-deprivation resting EEG).

71 subjects, 61 EEG ch @ 500 Hz, 300 s eyes-closed recordings per session.
Each subject has 2 sessions (ses-1, ses-2); participants.tsv 'SessionOrder'
maps session -> condition: "NS->SD" means ses-1=normal-sleep, ses-2=sleep-dep;
"SD->NS" means ses-1=sleep-dep, ses-2=normal-sleep.

Task = normal-sleep (NS, y=0) vs sleep-deprivation (SD, y=1) state decoding
from resting EEG — a within-subject design, so subject-disjoint CV is harder
(cross-subject generalization is the honest protocol here).

Data files are EEGLAB .set (header) + .fdt (binary). We stream: for each
eyes-closed recording download the .set + .fdt, read with mne, extract the 19
canonical channels, band-pass 1-40 Hz, decimate to 200 Hz, slice into 1-s
windows, z-score per window, accumulate, delete the raw files. Peak disk ~1
recording (~40 MB fdt).

Output data/processed_unified/sleepdep.npz:
  x[n,19,200] float16, y (0=NS, 1=SD), groups (subject id)

Usage:
  python3 src/preprocess_sleepdep.py [--out data/processed_unified/sleepdep.npz]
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
DS = "ds004902"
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


def load_session_order():
    """subject_id -> list of session->condition mapping.

    Returns dict: sub -> { 'ses-1': 'NS'|'SD', 'ses-2': 'NS'|'SD' }.
    """
    url = f"{BASE}{DS}/participants.tsv"
    txt = urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45).read().decode("utf-8")
    lines = [l for l in txt.splitlines() if l.strip()]
    hdr = lines[0].split("\t")
    oi = hdr.index("SessionOrder")
    out = {}
    for line in lines[1:]:
        p = line.split("\t")
        sub = p[0].strip()
        order = p[oi].strip()  # "NS->SD" | "SD->NS"
        first, second = (s.strip() for s in order.split("->"))
        out[sub] = {"ses-1": first, "ses-2": second}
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


def process_one(key, order, workdir, max_win):
    """key is the .set key; .fdt sits alongside."""
    import mne
    from mne.filter import filter_data
    from scipy.signal import resample_poly
    mne.set_log_level("ERROR")
    parts = key.split("/")            # ds004902/sub-XX/ses-Y/eeg/<name>_eeg.set
    sub, ses = parts[1], parts[2]
    cond = order.get(sub, {}).get(ses)
    if cond is None:
        return None
    y = 1 if cond.upper() == "SD" else 0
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
        nm = {}
        for i, n in enumerate(raw.ch_names):
            if n in CANON and n not in nm:
                nm[n] = i
        if len(nm) < 19:
            return ("fail-ch", f"{tag} ({len(nm)}/19)")
        X = raw.get_data()[list(nm[c] for c in CANON)].astype(np.float64)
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
    ap.add_argument("--out", default="data/processed_unified/sleepdep.npz")
    ap.add_argument("--workdir", default="data/raw/ds004902")
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)

    order = load_session_order()
    n_ns = sum(v == "NS" for d in order.values() for v in d.values())
    n_sd = sum(v == "SD" for d in order.values() for v in d.values())
    print(f"participants: {len(order)} | recordings NS={n_ns} SD={n_sd}", flush=True)

    # eyes-closed recordings only (cleaner resting spectra)
    keys = [k for k, _ in iter_keys(DS + "/")
            if k.endswith("_task-eyesclosed_eeg.set")]
    print(f"{len(keys)} eyes-closed recordings", flush=True)

    Xs, ys, gs = [], [], []
    stats = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, k, order, args.workdir, args.max_win_per_rec)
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
