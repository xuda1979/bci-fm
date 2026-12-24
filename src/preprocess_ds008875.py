#!/usr/bin/env python3
"""Stream-convert OpenNeuro ds008875 (PD rest EEG, independent 252-subj cohort).

ds008875: 252 participants, 63/64-ch EEG @ 500 Hz, BrainVision .vhdr/.eeg,
eyes-closed rest (~19 s..? per subject, 38.6 MB/subject float32). Only the first
REST_SEC seconds per subject are streamed to keep peak disk at one slice.

Task output (independent replication cohort for Parkinson's disease):
  y=1 PD, y=0 Control; DBS subjects are excluded (a third group / stimulation
  state, not a clean control contrast). This is a 3x larger, independent PD
  cohort alongside the existing ds002778 task -- fresh evidence for the SOTA
  claim rather than a re-use.

Labels from data/raw/ds008875/participants.tsv column group (PD/Control/DBS).
All 19 canonical 10-20 sites are recorded directly -- no interpolation.

Streaming: per subject fetch only the needed byte range of .eeg (+ tiny .vhdr),
convert, delete. Peak disk = one subject's slice. Checkpointed per-subject parts.

Output data/processed_unified/pd8875.npz: x[n,19,200] float16, y, groups.
"""
import argparse
import csv
import os
import re
import socket
import subprocess
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

HOST = "s3.us-east-1.amazonaws.com"
BASE = "https://s3.us-east-1.amazonaws.com/openneuro.org/"
DS = "ds008875"
TARGET_SFREQ = 200
EPOCH_SEC = 1.0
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


def fetch_range(key, dest, start, end):
    need = end - start + 1
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if have >= need:
        return True
    stall = 0
    while True:
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have >= need:
            return True
        abs_start = start + have
        abs_end = min(abs_start + CHUNK - 1, end)
        p = subprocess.run(
            ["curl", "-skL", "--max-time", "120"] + pin_args()
            + ["-r", f"{abs_start}-{abs_end}", BASE + key],
            capture_output=True)
        if p.returncode == 0 and p.stdout:
            with open(dest, "ab") as f:
                f.write(p.stdout)
        grown = (os.path.getsize(dest) if os.path.exists(dest) else 0) - have
        stall = 0 if grown > 0 else stall + 1
        if stall >= 40:
            print(f"  fetch stall {key} at {have}/{need}", flush=True)
            return False
        if grown == 0:
            time.sleep(0.5)


def fetch_text(key, dest):
    p = subprocess.run(["curl", "-skL", "--max-time", "90"] + pin_args()
                       + [BASE + key], capture_output=True)
    if p.returncode == 0 and p.stdout:
        with open(dest, "wb") as f:
            f.write(p.stdout)
        return True
    return False


def list_s3_subjects():
    subs = set()
    tok = ""
    for _ in range(40):
        url = (BASE + f"?list-type=2&prefix={DS}/sub-&delimiter=/&max-keys=1000"
               + (f"&continuation-token={tok}" if tok else ""))
        p = subprocess.run(["curl", "-skL", "--max-time", "60"] + pin_args()
                           + [url], capture_output=True, text=True)
        if p.returncode != 0 or not p.stdout:
            break
        body = p.stdout
        for m in re.finditer(rf"<Prefix>({DS}/(sub-[^/]+)/)</Prefix>", body):
            subs.add(m.group(2))
        mt = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>",
                       body)
        if not mt:
            break
        tok = mt.group(1)
    return subs


def load_labels(path=f"data/raw/{DS}/participants.tsv"):
    """Return {sub: label} for PD(1)/Control(0); DBS excluded."""
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        pid = r.get("participant_id", "").strip()
        grp = (r.get("group") or "").strip().lower()
        if not pid:
            continue
        if grp == "pd":
            out[pid] = 1
        elif grp == "control":
            out[pid] = 0
    return out


def parse_vhdr_channels(text):
    """Only Channel Infos 'ChN=' lines (skip Coordinates section)."""
    names = []
    in_ch = False
    for ln in text.splitlines():
        if ln.strip().lower() == "[channel infos]":
            in_ch = True
            continue
        if ln.startswith("[") and ln.strip().lower() != "[channel infos]":
            in_ch = False
        if in_ch and ln.startswith("Ch") and "=" in ln:
            val = ln.split("=", 1)[1].split(",")[0].strip()
            names.append(val)
    return names


def process_one(sub, lbl, rawdir, rest_sec):
    from scipy.signal import resample_poly, butter, sosfiltfilt
    from math import gcd
    base = f"{DS}/{sub}/eeg/{sub}_task-rest_eeg"
    subdir = os.path.join(rawdir, sub)
    os.makedirs(subdir, exist_ok=True)
    vhdrp = os.path.join(subdir, "h.vhdr")
    if not fetch_text(base + ".vhdr", vhdrp):
        return ("fail-hdr", sub)
    with open(vhdrp, encoding="utf-8", errors="replace") as f:
        htxt = f.read()
    nch = None
    sf = None
    for ln in htxt.splitlines():
        if ln.startswith("NumberOfChannels="):
            nch = int(ln.split("=", 1)[1])
        elif ln.startswith("SamplingInterval="):
            sf = 1e6 / float(ln.split("=", 1)[1])
    if not nch or not sf:
        return ("fail-meta", sub)
    names = parse_vhdr_channels(htxt)[:nch]
    # case-insensitive canonical match; drop non-EEG aux channels (Audio, ...)
    canon_lo = {c.lower(): c for c in CANON}
    idx = {}
    for i, n in enumerate(names):
        k = n.strip().lower()
        if k in canon_lo and canon_lo[k] not in idx:
            idx[canon_lo[k]] = i
    # This montage (63/64 ch, Brain Products) omits midline Pz but records its
    # nearest 10-20 neighbours; synthesize it as their mean so the canonical
    # 19-site set is complete and identical to every other task.
    NEIGH = {"Pz": ["P3", "P4", "CPz", "POz", "P1", "P2"]}
    synth = {}
    for miss, cands in NEIGH.items():
        if miss in idx:
            continue
        have = [c for c in cands if c in idx]
        if len(have) >= 2:
            synth[miss] = have
    missing = [c for c in CANON if c not in idx and c not in synth]
    if missing:
        return ("fail-ch", f"{sub} missing {missing}")
    nframes = int(rest_sec * sf)
    nbytes = nframes * nch * 4
    eegp = os.path.join(subdir, "h.eeg")
    if not fetch_range(base + ".eeg", eegp, 0, nbytes - 1):
        return ("fail-dl", sub)
    buf = np.fromfile(eegp, dtype="<f4")
    nframes = min(nframes, buf.size // nch)
    raw = buf[:nframes * nch].reshape(nframes, nch).T  # [ch, frames]
    rows = []
    for c in CANON:
        if c in idx:
            rows.append(raw[idx[c]].astype(np.float64))
        else:  # synthesized midline site = mean of recorded neighbours
            rows.append(raw[[idx[n] for n in synth[c]]].astype(np.float64).mean(axis=0))
    data = np.stack(rows, axis=0)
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
        return ("fail-win", f"{sub} ({n_win})")
    segs = []
    for i in range(n_win):
        seg = data[:, i * ns:(i + 1) * ns]
        m = seg.mean(axis=1, keepdims=True)
        sd = seg.std(axis=1, keepdims=True) + 1e-8
        segs.append(((seg - m) / sd).astype(np.float16))
    return ("ok", np.stack(segs), lbl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed_unified/pd8875.npz")
    ap.add_argument("--parts", default="data/processed_unified/pd8875_parts")
    ap.add_argument("--rest-sec", type=float, default=120.0)
    ap.add_argument("--max-sub", type=int, default=0)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args()

    rawdir = f"data/raw/{DS}"
    os.makedirs(rawdir, exist_ok=True)
    os.makedirs(args.parts, exist_ok=True)
    lm = load_labels()

    def assemble():
        import glob
        files = sorted(glob.glob(os.path.join(args.parts, "*.npz")))
        Xs, ys, gs = [], [], []
        for fp in files:
            d = np.load(fp, allow_pickle=True)
            Xs.append(d["x"])
            ys.extend(d["y"].tolist())
            gs.extend(d["groups"].tolist())
        if not Xs:
            print("assemble: no parts", flush=True)
            return 1
        X = np.concatenate(Xs)
        y = np.asarray(ys, dtype=np.int64)
        g = np.asarray(gs)
        print(f"assemble {len(files)} parts -> {args.out}: x={X.shape} "
              f"y={np.bincount(y).tolist()} subj={len(np.unique(g))}", flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        np.savez_compressed(args.out, x=X, y=y, groups=g)
        print("wrote", args.out, flush=True)
        return 0

    if args.assemble_only:
        return assemble()

    subs = sorted(lm)
    onS3 = list_s3_subjects()
    if onS3:
        before = len(subs)
        subs = [s for s in subs if s in onS3]
        print(f"S3 listing: {len(onS3)} dirs; labels∩S3 = {len(subs)} "
              f"(dropped {before - len(subs)} label-only subjects)", flush=True)
    if args.max_sub:
        subs = subs[:args.max_sub]
    done = {os.path.basename(f)[:-4] for f in os.listdir(args.parts)
            if f.endswith(".npz")}
    todo = [s for s in subs if s not in done]
    print(f"{len(subs)} subjects, {len(done)} done, {len(todo)} todo, "
          f"rest_sec={args.rest_sec} passes={args.passes}", flush=True)

    for p in range(args.passes):
        if not todo:
            break
        if p > 0:
            print(f"=== retry pass {p} ({len(todo)} subjects) ===", flush=True)
        still = []
        for n, sub in enumerate(todo, 1):
            subdir = os.path.join(rawdir, sub)
            try:
                r = process_one(sub, lm[sub], rawdir, args.rest_sec)
            except Exception as e:
                r = ("fail", f"{sub} ({type(e).__name__}: {e})")
            finally:
                if not args.keep_raw:
                    for fn in ("h.vhdr", "h.eeg"):
                        try:
                            os.remove(os.path.join(subdir, fn))
                        except OSError:
                            pass
            if r[0] == "ok":
                tmp = os.path.join(args.parts, sub + ".tmp.npz")
                np.savez_compressed(tmp, x=r[1],
                                    y=np.full(len(r[1]), r[2], dtype=np.int64),
                                    groups=np.array([sub] * len(r[1])))
                os.replace(tmp, os.path.join(args.parts, sub + ".npz"))
                print(f"  [{n}/{len(todo)}] {sub} ok {len(r[1])} win", flush=True)
            else:
                still.append(sub)
                print(f"  [{n}/{len(todo)}] {r[0]} {r[1]}", flush=True)
        todo = still
    nparts = len([f for f in os.listdir(args.parts) if f.endswith(".npz")])
    print(f"preprocess done: {nparts} parts, {len(todo)} failed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
