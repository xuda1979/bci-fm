#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds007427 (preclinical Alzheimer's EEG).

PSEN1-E280A mutation carriers vs matched non-carriers (Colombian kindred,
PLOS ONE 2026, doi 10.1371/journal.pone.0343722). Task #32: CARRIER 2-class —
G1 (asymptomatic carriers, n=32) vs G2 (matched non-carriers, n=38) from
participant_id prefix in participants.tsv. Baseline session ses-V0, task-CE
= eyes-closed resting, Neuroscan cap, BrainVision .vhdr/.eeg, 60 channels
@ 1000 Hz (SamplingInterval=1000us, IEEE_FLOAT_32 MULTIPLEXED), right-mastoid
reference, ~330 s/subject. Channels are uppercase extended-10/20 names; all
19 canonical channels resolve by name (FP1..O2), no coordinate matching needed.

Windows: 1 s @ 1000 Hz native, hop 0.5 s, bandpass 1-40, resample_poly 1/5 ->
200 Hz, per-window per-channel z-score float16 (unified pdio contract).

Usage: python3 src/preprocess_ds007427.py [--workers N] [--limit N]
Output: data/processed_unified/ds007427.npz  {x: (N,19,200) f16, y: (N,) i8,
groups: (N,) i16 subject idx}
"""
import argparse
import functools
import os
import re
import sys
import time
import urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_amphetamine import S3, fetch, _install_dns_fallback  # noqa: E402
from scipy.signal import butter, sosfiltfilt, resample_poly  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

DS = "ds007427"
RAW = f"data/raw/{DS}"
OUT_NPZ = f"data/processed_unified/{DS}.npz"
CACHE = os.path.join(RAW, "wincache")

CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4",
         "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
# vhdr stores uppercase names
CANON_UP = [c.upper() for c in CANON]


def parse_vhdr_channels(vhdr_path):
    """Return ordered channel names from [Channel Infos] Ch<N>=NAME,... lines."""
    names = []
    pat = re.compile(r"^Ch(\d+)=")
    with open(vhdr_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if m:
                fields = line.split("=", 1)[1].split(",")
                names.append(fields[0].strip())
    return names


def process_subject(sub, sub_idx, max_win=700):
    """sub: 'sub-G1000' ... Returns (sub_idx, x (n,19,200) f16, y (n,)) or None."""
    wsub = os.path.join(CACHE, f"wsub-{sub}.npz")
    if os.path.exists(wsub):
        d = np.load(wsub)
        print(f"{sub}: wsub cache {len(d['y'])} windows", flush=True)
        return int(d["g"]), d["x"], d["y"]
    base = f"{S3}{DS}/{sub}/ses-V0/eeg/{sub}_ses-V0_task-CE"
    vhdr_local = os.path.join(CACHE, f"{sub}_eeg.vhdr")
    eeg_local = os.path.join(CACHE, f"{sub}_eeg.eeg")

    def dl(url, local, min_size=1000):
        if os.path.exists(local) and os.path.getsize(local) >= min_size:
            return
        # low-disk guard: only gate actual downloads (~79MB); cached subjects
        # process locally and FREE space, so must not be blocked here
        st = os.statvfs(RAW)
        free_gb = st.f_bavail * st.f_frsize / 1e9
        if free_gb < 2.5:
            raise SystemExit(f"low disk {free_gb:.1f}GB free")
        tmp = local + ".part"
        for a in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    exp = r.headers.get("Content-Length")
                    with open(tmp, "wb") as fh:
                        while True:
                            chunk = r.read(1 << 20)
                            if not chunk:
                                break
                            fh.write(chunk)
                got = os.path.getsize(tmp)
                if exp is not None and got != int(exp):
                    raise IOError(f"short read {got}!={exp}")
                os.replace(tmp, local)
                return
            except Exception as e:  # noqa: BLE001
                if a == 4:
                    raise
                print(f"{sub}: retry {a+1} {e}", flush=True)
                time.sleep(3 + 3 * a)

    try:
        dl(f"{base}_eeg.vhdr", vhdr_local)
        dl(f"{base}_eeg.eeg", eeg_local, min_size=10_000_000)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"{sub}: fetch failed {e}", flush=True)
        return None

    labels = parse_vhdr_channels(vhdr_path=vhdr_local)
    idx_of = {}
    for i, lab in enumerate(labels):
        idx_of.setdefault(lab, i)
    picks = [idx_of.get(cu) for cu in CANON_UP]
    n_ok = sum(p is not None for p in picks)
    if n_ok < 16:
        print(f"{sub}: <16 chan resolved ({n_ok}/19) {labels}", flush=True)
        return None

    nbchan = len(labels)
    win, gap = 1000, 500  # 1 s window, 0.5 s hop @ 1000 Hz
    fsize = os.path.getsize(eeg_local)
    pnts = fsize // (nbchan * 4)
    if pnts * nbchan * 4 != fsize:
        print(f"{sub}: eeg size {fsize} not multiple of {nbchan}*4", flush=True)
        return None
    sos = butter(4, [1, 40], btype="band", fs=1000, output="sos")

    xs, ys = [], []
    with open(eeg_local, "rb") as fh:
        n_avail = (pnts - win) // gap + 1
        n_w = min(n_avail, max_win)
        for w in range(n_w):
            st = w * gap
            fh.seek(st * nbchan * 4)
            buf = np.frombuffer(fh.read(nbchan * win * 4), dtype="<f4")
            if buf.size < nbchan * win:
                break
            buf = buf.reshape(win, nbchan).T  # (nbchan, win)
            real = np.vstack([buf[p].astype(np.float32) for p in picks
                              if p is not None])
            real = sosfiltfilt(sos, real, axis=1)
            # uV scale (resolution 0.1 uV): reject >2 mV artifacts and
            # near-flat channels
            if np.max(np.abs(real)) > 2000 or np.min(np.std(real, axis=1)) < 1e-2:
                continue
            real = resample_poly(real, 1, 5, axis=1)  # 1000 -> 200 Hz
            if real.shape[1] < 200:
                continue
            seg = np.zeros((19, 200), np.float32)
            ri = 0
            for i, p in enumerate(picks):
                if p is not None:
                    seg[i] = real[ri]
                    ri += 1
            mu = seg.mean(axis=1, keepdims=True)
            sd = seg.std(axis=1, keepdims=True) + 1e-6
            xs.append(((seg - mu) / sd).astype(np.float16))
            ys.append(1)  # all subjects here are carriers or controls; y set below
    if not xs:
        print(f"{sub}: no windows", flush=True)
        return None
    X = np.stack(xs)
    # label from prefix: G1*=carrier(1), G2*=non-carrier(0)
    lab = 1 if sub.startswith("sub-G1") else 0
    Y = np.full(len(X), lab, np.int8)
    print(f"{sub}: {len(X)} windows label={lab} chans={n_ok}/19", flush=True)
    np.savez(wsub, g=np.int16(sub_idx), x=X, y=Y)
    for p in (eeg_local,):
        try:
            os.remove(p)
        except OSError:
            pass
    return sub_idx, X, Y


def _job(j):
    s, i = j
    _install_dns_fallback()  # spawn workers don't inherit __main__ setup
    return process_subject(s, i, max_win=700)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N subjects")
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    _install_dns_fallback()

    pfile = os.path.join(RAW, "participants.tsv")
    if not os.path.exists(pfile):
        with open(pfile, "wb") as fh:
            fh.write(fetch(f"{S3}{DS}/participants.tsv"))
    subs = []
    with open(pfile, encoding="utf-8-sig") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        pi = hdr.index("participant_id")
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) <= pi:
                continue
            pid = c[pi]
            pid = pid[4:] if pid.startswith("sub-") else pid
            if pid.startswith("G1") or pid.startswith("G2"):
                subs.append("sub-" + pid)
    # participants.tsv lists subjects with no EEG on S3; intersect with actual
    # S3 subject prefixes so the pool never retries phantom IDs.
    import urllib.request
    req = urllib.request.Request(
        f"{S3}?list-type=2&prefix={DS}/&delimiter=/&max-keys=200",
        headers={"User-Agent": "python-urllib"})
    listing = urllib.request.urlopen(req, timeout=60).read().decode()
    present = set(re.findall(r"<Prefix>" + DS + r"/(sub-[^/]+)/</Prefix>", listing))
    missing = [s for s in subs if s not in present]
    if missing:
        print(f"skipping {len(missing)} subjects with no S3 data: "
              f"{','.join(missing[:8])}{'...' if len(missing) > 8 else ''}", flush=True)
    subs = [s for s in subs if s in present]
    if args.limit:
        subs = subs[:args.limit]
    print(f"subjects: {len(subs)} (G1+G2)", flush=True)

    allx, ally, allg = [], [], []
    jobs = [(s, i) for i, s in enumerate(subs)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_job, jobs):
            if res is None:
                continue
            g, x, y = res
            allx.append(x); ally.append(y); allg.append(np.full(len(y), g, np.int16))
    if not allx:
        print("NO DATA"); sys.exit(1)
    X = np.concatenate(allx); Y = np.concatenate(ally); G = np.concatenate(allg)
    np.savez(OUT_NPZ, x=X, y=Y, groups=G)
    print(f"DS007427 PREPROCESS DONE: {X.shape} subjects={len(set(G.tolist()))} "
          f"carrier={int((Y==1).sum())} noncarrier={int((Y==0).sum())} -> {OUT_NPZ}",
          flush=True)
