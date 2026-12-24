#!/usr/bin/env python3
"""Stream-convert OpenNeuro ds003474 (ProbabilisticSelection & Depression).

ds003474: 122 subjects, 64-ch EEG @ 500 Hz, EEGLAB .set + .fdt, task
ProbabilisticSelection, ~713 s/rec. Labels from participants.tsv BDI score:
mild-depression threshold BDI >= 14 -> 1 (depressed), else 0 (control).

Disk-constrained streaming: per subject chunked-range curl -> convert to
canonical windows -> delete raw. Each converted subject is saved as its own
npz shard under data/processed_unified/ds3474_parts/<sub>.npz so that:
  * a crash never loses completed work (resume is automatic);
  * transient network failures are retried in later passes rather than being
    permanently treated as "missing";
  * multiple workers can run disjoint subject shards in parallel (`--shard i/n`);
    their raw downloads are disjoint so there is no race.

--assemble merges all per-subject shards into dep3474.npz.

Output data/processed_unified/dep3474.npz: x[n,19,200] float16, y, groups.
"""
import argparse
import glob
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
TASK = "ProbabilisticSelection"
CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
CHUNK = 4 << 20
_PIN = {}
BDI_CUT = 14
RAWDIR = "data/raw/ds003474"
PARTS = "data/processed_unified/ds3474_parts"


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


def curl_size(key, tries=4):
    for a in range(tries):
        p = subprocess.run(["curl", "-skIL", "--max-time", "60"] + pin_args()
                           + [BASE + key], capture_output=True, text=True)
        cls = [ln.split(":", 1)[1].strip() for ln in p.stdout.splitlines()
               if ln.lower().startswith("content-length:")]
        num = [c for c in cls if c.isdigit()]
        if p.returncode == 0 and num:
            return int(num[-1])
        time.sleep(1 + a)
    return None


def fetch(key, dest, total):
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if total and have >= total:
        return True
    stall = 0
    while True:
        start = os.path.getsize(dest) if os.path.exists(dest) else 0
        if total and start >= total:
            return True
        if total and start > total:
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


def load_labels(path=os.path.join(RAWDIR, "participants.tsv")):
    """Return {sub: 0/1} from BDI >= BDI_CUT."""
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split("\t")]
    pi, bi = hdr.index("participant_id"), hdr.index("BDI")
    for line in lines[1:]:
        p = line.split("\t")
        try:
            bdi = float(p[bi])
        except (ValueError, IndexError):
            continue
        out[p[pi].strip()] = 1 if bdi >= BDI_CUT else 0
    return out


def process_one(set_path, label, max_win):
    import mne
    from scipy.signal import resample_poly, butter, sosfiltfilt
    from math import gcd
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
    sf = float(raw.info["sfreq"])
    lc = {}
    for i, n in enumerate(raw.ch_names):
        k = str(n).strip().lower()
        if k not in lc:
            lc[k] = i
    idx = {}
    for c in CANON:
        if c.lower() in lc:
            idx[c] = lc[c.lower()]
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
    return ("ok", np.stack(segs), label)


def do_subject(sub, label, max_win, keep_raw):
    """Download+convert one subject; write its shard. Returns status string."""
    base = f"ds003474/{sub}/eeg/{sub}_task-{TASK}_eeg"
    subdir = os.path.join(RAWDIR, sub)
    os.makedirs(subdir, exist_ok=True)
    setp = os.path.join(subdir, os.path.basename(base) + ".set")
    fdtp = os.path.join(subdir, os.path.basename(base) + ".fdt")
    r = ("error", sub)
    try:
        sz_set = curl_size(base + ".set")
        sz_fdt = curl_size(base + ".fdt")
        if not sz_set or not sz_fdt:
            return "netsize"          # transient: retry in a later pass
        if not (fetch(base + ".set", setp, sz_set)
                and fetch(base + ".fdt", fdtp, sz_fdt)):
            return "dlfail"           # transient: retry in a later pass
        try:
            r = process_one(setp, label, max_win)
        except Exception as e:
            return f"fail:{type(e).__name__}"
    finally:
        if not keep_raw:
            for f in (setp, fdtp):
                try:
                    os.remove(f)
                except OSError:
                    pass
            try:
                os.rmdir(subdir)
            except OSError:
                pass
    if r[0] == "ok":
        os.makedirs(PARTS, exist_ok=True)
        np.savez_compressed(
            os.path.join(PARTS, f"{sub}.npz"),
            x=r[1], y=np.full(len(r[1]), r[2], dtype=np.int64),
            groups=np.full(len(r[1]), sub))
        return "ok"
    print(f"  {sub} {r[0]} {r[1]}", flush=True)
    return r[0]


def assemble(out):
    files = sorted(glob.glob(os.path.join(PARTS, "*.npz")))
    if not files:
        print("ERROR: no shards", flush=True)
        return 1
    Xs, ys, gs = [], [], []
    for f in files:
        d = np.load(f)
        Xs.append(d["x"]); ys.append(d["y"]); gs.append(d["groups"])
    X = np.concatenate(Xs); y = np.concatenate(ys); g = np.concatenate(gs)
    print(f"out {out}: x={X.shape} y={np.bincount(y).tolist()} "
          f"subj={len(np.unique(g))}", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, x=X, y=y, groups=g)
    print("wrote", out, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed_unified/dep3474.npz")
    ap.add_argument("--max-win", type=int, default=300)
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n subject shard")
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()

    if args.assemble_only:
        return assemble(args.out)

    os.makedirs(RAWDIR, exist_ok=True)
    ptp = os.path.join(RAWDIR, "participants.tsv")
    if not os.path.exists(ptp):
        key = "ds003474/participants.tsv"
        sz = curl_size(key)
        if not sz or not fetch(key, ptp, sz):
            print("ERROR: cannot fetch participants.tsv", flush=True)
            return 1
    gm = load_labels(ptp)
    subs = sorted(gm)

    si, sn = (int(x) for x in args.shard.split("/"))
    subs = [s for i, s in enumerate(subs) if i % sn == si]
    print(f"shard {si}/{sn}: {len(subs)} subjects", flush=True)

    done = {os.path.basename(f)[:-4]
            for f in glob.glob(os.path.join(PARTS, "*.npz"))}
    print(f"already done: {len(done)}", flush=True)

    stats = {}
    for p in range(args.passes):
        todo = [s for s in subs if s not in done]
        if not todo:
            break
        print(f"pass {p}: {len(todo)} todo", flush=True)
        for n, sub in enumerate(todo, 1):
            st = do_subject(sub, gm[sub], args.max_win, args.keep_raw)
            stats[st] = stats.get(st, 0) + 1
            if st == "ok":
                done.add(sub)
                for f in glob.glob(os.path.join(RAWDIR, sub, "*.part")):
                    try:
                        os.remove(f)
                    except OSError:
                        pass
            print(f"  [{n}/{len(todo)}] {sub} {st} {stats}", flush=True)
        hard = sum(v for k, v in stats.items() if k.startswith("fail") or k == "ok")
        if not [s for s in subs if s not in done]:
            break
        time.sleep(5)

    left = [s for s in subs if s not in done]
    print(f"done={len(subs) - len(left)}/{len(subs)} left={left}", flush=True)
    if args.assemble:
        assemble(args.out)
    return 0 if not left else 2


if __name__ == "__main__":
    sys.exit(main())
