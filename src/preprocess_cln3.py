#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds008896 (CLN3 / Batten disease vs healthy).

95 children-adolescents, resting-state EEG, preprocessed EEGLAB epochs
(56 epochs x 19 ch x 800 samples @ 200 Hz = 4 s epochs).  CC0.
This is a NEW task category — 罕见神经退行性疾病 CLN3（Batten 病）vs 健康对照 —
distinct from every prior task (no overlap with epilepsy/Parkinson/dementia).

The .set files are self-contained (data inline, no companion .fdt) and already
carry the exact 19 canonical 10-20 channels, so no montage mapping is needed.
Each 4 s epoch is sliced into four 1 s windows, z-scored per window.

Output data/processed_unified/cln3.npz:
  x[n,19,200] float16, y (0=healthy, 1=CLN3), groups (subject id)

Usage:
  python3 src/preprocess_cln3.py [--out data/processed_unified/cln3.npz]
      [--max-epoch-per-rec 56] [--workers 3]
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
DS = "ds008896"
TARGET_SFREQ = 200
EPOCH_SEC = 1.0
CANON = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]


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


def load_labels():
    """subject -> y (0=healthy, 1=CLN3)."""
    url = f"{BASE}{DS}/participants.tsv"
    txt = urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45).read().decode("utf-8")
    lines = [l for l in txt.splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split("\t")]
    gi = hdr.index("group")
    out = {}
    for line in lines[1:]:
        p = line.split("\t")
        if len(p) <= gi:
            continue
        sub = p[0].strip()
        grp = p[gi].strip().lower()
        if grp == "cln3":
            out[sub] = 1
        elif grp in ("healthy", "hv", "control", "ctrl", "healthycontrol"):
            out[sub] = 0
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


def process_one(key, labels, workdir, max_epoch):
    import mne
    mne.set_log_level("ERROR")
    parts = key.split("/")           # ds008896/sub-CLN301/eeg/sub-..._eeg.set
    sub = parts[1]
    y = labels.get(sub)
    if y is None:
        return ("skip", sub)
    dst = os.path.join(workdir, sub + ".set")
    try:
        if not download(BASE + key, dst):
            return ("fail-dl", sub)
        ep = mne.io.read_epochs_eeglab(dst, verbose=False, uint16_codec=None)
        # map to canonical channel order (exact names present)
        name2idx = {n: i for i, n in enumerate(ep.ch_names)}
        if not all(c in name2idx for c in CANON):
            return ("fail-ch", f"{sub} missing {[c for c in CANON if c not in name2idx]}")
        picks = [name2idx[c] for c in CANON]
        data = ep.get_data(picks=picks)          # (n_ep, 19, T)
        sf = float(ep.info["sfreq"])
        ns = int(round(sf * EPOCH_SEC))
        n_ep = data.shape[0]
        if max_epoch and n_ep > max_epoch:
            sel = np.linspace(0, n_ep - 1, max_epoch).astype(int)
        else:
            sel = np.arange(n_ep)
        segs = []
        for e in sel:
            tr = data[e]                          # (19, T)
            T = tr.shape[1]
            n_win = T // ns
            for w in range(n_win):
                seg = tr[:, w * ns:(w + 1) * ns]
                if seg.shape[1] != ns:
                    continue
                m = seg.mean(axis=1, keepdims=True)
                sd = seg.std(axis=1, keepdims=True) + 1e-8
                segs.append(((seg - m) / sd).astype(np.float16))
        if not segs:
            return ("fail-win", sub)
        return ("ok", sub, y, np.stack(segs))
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
    ap.add_argument("--out", default="data/processed_unified/cln3.npz")
    ap.add_argument("--workdir", default="data/raw/ds008896")
    ap.add_argument("--max-epoch-per-rec", type=int, default=56)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)

    labels = load_labels()
    n_pos = sum(v == 1 for v in labels.values())
    n_neg = sum(v == 0 for v in labels.values())
    print(f"subjects: {len(labels)} | CLN3={n_pos} healthy={n_neg}", flush=True)

    keys = [k for k, _ in iter_keys(DS + "/")
            if k.endswith("_task-rest_desc-preproc_eeg.set") and "derivatives" not in k
            and k.split("/")[1] in labels]
    print(f"{len(keys)} resting recordings", flush=True)

    Xs, ys, gs = [], [], []
    stats = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, k, labels, args.workdir, args.max_epoch_per_rec)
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
