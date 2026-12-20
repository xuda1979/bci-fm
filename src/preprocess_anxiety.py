#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds007609 (trait-anxiety resting EEG).

52 young adults, eyes-open resting-state EEG (BioSemi 256-ch, 1000 Hz).
Trait/state anxiety from the State-Trait Anxiety Inventory (STAI) in
phenotype/stai.tsv.  CC0.  This is a NEW task category — 焦虑 / trait-anxiety
phenotyping — distinct from depression (ds003478) and schizophrenia (ds004000).

Channel names in the .set are generic BioSemi electrodes E1..E256 but the file
embeds 3D positions, so we map to the 19 canonical 10-20 sites by nearest
3D unit-vector with greedy distinct assignment (one source electrode per target).

Task = high trait-anxiety (>= median) vs low, a subject-level 2-class problem
evaluated cross-subject.  stai_state / stai_trait raw scores are also saved.

Streaming: per recording download the small .set + the large .fdt, load with
mne, band-pass 1-40 Hz, decimate to 200 Hz, slice 1-s windows, z-score per
window, accumulate, delete raw.  Peak disk ~1 rec/worker (≈150 MB).

Output data/processed_unified/anxiety.npz:
  x[n,19,200] float16, y (0=low-trait, 1=high-trait), groups (subject id),
  trait (raw STAI trait score per window), state (raw STAI state score)

Usage:
  python3 src/preprocess_anxiety.py [--out data/processed_unified/anxiety.npz]
      [--max-win-per-rec 300] [--workers 2]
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
DS = "ds007609"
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


def _fetch_tsv(key):
    url = f"{BASE}{DS}/{key}"
    txt = urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45).read().decode("utf-8")
    lines = [l for l in txt.splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split("\t")]
    rows = []
    for line in lines[1:]:
        p = line.split("\t")
        if len(p) == len(hdr):
            rows.append(dict(zip(hdr, [x.strip() for x in p])))
    return rows


def load_labels():
    """subject -> (y_high_trait, trait, state) using median split on trait."""
    rows = _fetch_tsv("phenotype/stai.tsv")
    trait = {}
    state = {}
    for r in rows:
        sub = r["participant_id"]
        try:
            trait[sub] = float(r["stai_trait"])
            state[sub] = float(r["stai_state"])
        except (KeyError, ValueError):
            continue
    if not trait:
        return {}
    vals = np.array(list(trait.values()))
    med = float(np.median(vals))
    out = {}
    for sub, t in trait.items():
        out[sub] = (1 if t >= med else 0, t, state.get(sub, float("nan")))
    return out, med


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


def map19(raw):
    """Nearest 3D montage mapping to the 19 canonical sites (greedy distinct)."""
    from mne.channels import make_standard_montage
    try:
        pos = raw.get_montage().get_positions()["ch_pos"]
    except Exception:
        return None
    std = make_standard_montage("standard_1020").get_positions()["ch_pos"]

    def u3(p):
        v = np.asarray(p, dtype=np.float64)
        n = np.linalg.norm(v) + 1e-9
        return v / n

    names = list(raw.ch_names)
    src = {n: u3(pos[n]) for n in names if n in pos and np.linalg.norm(pos[n]) > 0}
    if len(src) < 19:
        return None
    avail = dict(src)
    idx = []
    for c in CANON:
        t = u3(std[c])
        best = min(avail, key=lambda k: float(np.linalg.norm(avail[k] - t)))
        idx.append(names.index(best))
        del avail[best]
    return idx


def process_one(key, labels, workdir, max_win):
    import mne
    from scipy.signal import resample_poly, butter, sosfiltfilt
    mne.set_log_level("ERROR")
    parts = key.split("/")           # ds007609/sub-XXXX/eeg/sub-XXXX_task-rest_eeg.set
    sub = parts[1]
    lab = labels.get(sub)
    if lab is None:
        return ("skip", sub)
    y, trait, state = lab
    set_dst = os.path.join(workdir, sub + ".set")
    fdt_dst = os.path.join(workdir, sub + ".fdt")
    try:
        if not download(BASE + key, set_dst):
            return ("fail-dl", sub + ".set")
        fdt_key = key[:-4] + ".fdt"     # ..._eeg.set -> ..._eeg.fdt
        if not download(BASE + fdt_key, fdt_dst):
            return ("fail-dl", sub + ".fdt")
        raw = mne.io.read_raw_eeglab(set_dst, preload=True)
        sf = float(raw.info["sfreq"])
        picks = map19(raw)
        if picks is None:
            return ("fail-ch", f"{sub} (montage/map)")
        X = raw.get_data(picks=picks).astype(np.float64)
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
        return ("ok", sub, y, trait, state, np.stack(segs))
    except Exception as e:
        return ("fail", f"{sub} {str(e)[:80]}")
    finally:
        for f in (set_dst, set_dst + ".part", fdt_dst, fdt_dst + ".part"):
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed_unified/anxiety.npz")
    ap.add_argument("--workdir", default="data/raw/ds007609")
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)

    labels, med = load_labels()
    n_pos = sum(v[0] == 1 for v in labels.values())
    n_neg = sum(v[0] == 0 for v in labels.values())
    print(f"subjects: {len(labels)} | high-trait={n_pos} low-trait={n_neg} "
          f"(trait median={med})", flush=True)

    keys = [k for k, _ in iter_keys(DS + "/")
            if k.endswith("_task-rest_eeg.set") and "derivatives" not in k
            and k.split("/")[1] in labels]
    print(f"{len(keys)} resting recordings", flush=True)

    Xs, ys, gs, tr, st = [], [], [], [], []
    stats = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, k, labels, args.workdir, args.max_win_per_rec)
                for k in keys]
        for n, fut in enumerate(cf.as_completed(futs), 1):
            r = fut.result()
            if r[0] == "ok":
                _, sub, y, trait, state, W = r
                Xs.append(W)
                ys.extend([y] * len(W))
                gs.extend([sub] * len(W))
                tr.extend([trait] * len(W))
                st.extend([state] * len(W))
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
    np.savez_compressed(args.out, x=X, y=y, groups=g,
                        trait=np.asarray(tr, dtype=np.float32),
                        state=np.asarray(st, dtype=np.float32))
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
