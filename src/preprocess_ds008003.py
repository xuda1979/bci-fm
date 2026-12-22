#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds008003 (misophonia WM silent-retention EEG).

Task #31: misophonia vs healthy control 2-class from EEG during the silent
retention interval of a pitch-matching working-memory task.

Source: ds008003/derivatives/reCleaned Cluster analysis/subNNN/subNNNSci.set
  - EEGLAB .set, epoched: data (70ch, 3328 samples, ~73 trials) @ 256 Hz
  - ICA-cleaned reCleaned derivatives, ~68MB/subject, 55 subjects
    (README: 23 misophonic / 32 control; labels in EEG.group)
  - 54-subject list from code/subIndexGen.m

Pipeline (mirrors preprocess_ieem.py):
  - per-subject 8-sign geometric mapping of the 64-ch montage -> canonical 19
  - 1 s windows (256 samples @ 256 Hz), hop 0.5 s, within trial (no cross-trial)
  - bandpass 1-40 Hz; artifact reject on REAL channels only (>2000 uV or flat);
    zero-fill unmatched channels; resample_poly 25/32 -> 200 Hz
  - per-window z-score, float16; cap 900 windows/subject (evenly spaced)
  - wsub-*.npz per-subject cache in logs/ds008003/wincache; raw .set deleted
    after processing (ENOSPC-safe, resume-safe)

Output: data/processed_unified/miso.npz {x, y, groups}; Control=0, Misophonia=1
"""
import argparse
import functools
import itertools
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.io as sio
from scipy.signal import butter, sosfiltfilt, resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

S3 = "https://s3.amazonaws.com/openneuro.org/"
RAW = "logs/ds008003/rawcache"
WCACHE = "logs/ds008003/wincache"
OUT_NPZ = "data/processed_unified/miso.npz"

# 54 subjects from code/subIndexGen.m ("as of 06/25/25")
SUBJECTS = [103, 105, 106, 107, 110, 111, 112, 113, 114, 119, 120, 123, 126,
            128, 129, 149, 150, 151, 159, 160, 164, 165, 166, 168, 169, 170,
            171, 172, 173, 178, 180, 185, 189, 190, 191, 192, 198, 199, 201,
            205, 206, 208, 210, 212, 213, 215, 221, 222, 223, 226, 227, 229,
            232, 233]

CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4",
         "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]

# standard_1005 canonical positions on the unit sphere (computed lazily)
_POS19 = None


def pos19():
    global _POS19
    if _POS19 is None:
        import mne
        mne.set_log_level("ERROR")
        mont = mne.channels.make_standard_montage("standard_1005")
        pos = mont.get_positions()["ch_pos"]
        C = np.array([pos[c] for c in CANON])
        _POS19 = C / np.linalg.norm(C, axis=1, keepdims=True)
    return _POS19


def match_19(ch_names, ch_xyz):
    """Per-subject geometric matching: try all 8 axis-sign conventions, keep
    the one maximizing mean cosine similarity for the greedy best matches.
    Returns list of 19 source indices (None where unmatched)."""
    C = pos19()
    P = np.asarray(ch_xyz, dtype=float)
    keep = np.isfinite(P).all(axis=1) & (np.linalg.norm(P, axis=1) > 0)
    names = [str(n).strip().upper() for n in ch_names]
    P = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)

    best = None
    for sx, sy, sz in itertools.product([1, -1], repeat=3):
        Q = P * np.array([sx, sy, sz])
        S = Q @ C.T  # (n_el, 19)
        idx, cos = [], []
        used = set()
        for j in range(19):
            # prefer same-name electrode if present and unused
            cand = None
            order = np.argsort(-S[:, j])
            for i in order:
                if int(i) in used:
                    continue
                if names[int(i)] == CANON[j].upper():
                    cand = int(i)
                    break
            if cand is None:
                i = int(S[:, j].argmax())
                k = 0
                while int(i) in used and k < len(order):
                    i = int(order[k])
                    k += 1
                cand = i
            used.add(cand)
            idx.append(cand)
            cos.append(float(S[cand, j]))
        m = float(np.mean(cos))
        if best is None or m > best[0]:
            best = (m, idx, cos, (sx, sy, sz))
    m, idx, cos, signs = best
    n_ok = sum(1 for c in cos if c > 0.92)
    return idx, m, n_ok


def fetch(url, local, min_size=1000):
    """Stream url -> local atomically unless a valid local copy exists."""
    if os.path.exists(local) and os.path.getsize(local) >= min_size:
        return
    os.makedirs(os.path.dirname(local), exist_ok=True)
    tmp = local + ".part"
    st = os.statvfs("/")
    free_gb = (st.f_bavail * st.f_frsize) / 1e9
    if free_gb < 3.0:
        raise SystemExit(f"low disk: {free_gb:.1f}GB free, refusing download")
    last = None
    for attempt in range(4):
        try:
            t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bci-fm/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            sz = os.path.getsize(tmp)
            if sz < min_size:
                raise IOError(f"short file {sz}B")
            os.rename(tmp, local)
            dt = time.time() - t0
            print(f"  fetched {os.path.basename(local)} {sz/1e6:.0f}MB in {dt:.0f}s", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise IOError(f"fetch failed {url}: {last}")


def chanlocs_of(EEG):
    """Extract (names, xyz) from EEGLAB chanlocs struct."""
    cl = EEG.chanlocs
    n = len(cl)
    names, xyz = [], []
    for i in range(n):
        r = cl[i]
        lab = str(r.labels.item()) if hasattr(r.labels, "item") else str(r.labels)
        names.append(lab)
        try:
            xyz.append([float(r.X), float(r.Y), float(r.Z)])
        except (AttributeError, TypeError, ValueError):
            xyz.append([np.nan, np.nan, np.nan])
    return names, np.array(xyz)


def process_subject(subnum, max_win=900):
    """subnum: int subject id (e.g. 105). Returns (sub_id, x, y) or None."""
    sub = f"sub{subnum}"
    wsub = os.path.join(WCACHE, f"wsub-{sub}.npz")
    if os.path.exists(wsub):
        d = np.load(wsub, allow_pickle=True)
        return sub, d["x"], d["y"]

    os.makedirs(RAW, exist_ok=True)
    os.makedirs(WCACHE, exist_ok=True)
    path = f"ds008003/derivatives/reCleaned Cluster analysis/{sub}/{sub}Sci.set"
    local = os.path.join(RAW, f"{sub}Sci.set")
    url = S3 + urllib.parse.quote(path)
    try:
        fetch(url, local, min_size=10_000_000)
    except (IOError, SystemExit) as e:
        print(f"{sub}: fetch failed: {e}", flush=True)
        return None

    try:
        m = sio.loadmat(local, squeeze_me=True, struct_as_record=False)
    except Exception as e:  # noqa: BLE001
        print(f"{sub}: load failed: {e}", flush=True)
        return None

    ks = {k for k in m.keys() if not k.startswith("__")}
    if "EEG" in ks:
        EEG = m["EEG"]
        data = EEG.data
        srate = float(EEG.srate)
        group = str(EEG.group)
        cond = str(getattr(EEG, "condition", "?"))
    else:  # fields saved flat (subIndexGen-style save)
        data = m["data"]
        srate = float(m["srate"])
        group = str(m.get("group", "?"))
        cond = str(m.get("condition", "?"))
    lab = 0 if group.lower().startswith("control") else 1

    names, xyz = chanlocs_of(EEG if "EEG" in ks else _FakeCL(m))
    idx, mcos, n_ok = match_19(names, xyz)
    if n_ok < 15:
        print(f"{sub}: only {n_ok}/19 channels resolved (mean cos {mcos:.3f}), skip", flush=True)
        return None

    # data: (nchan, nsamples, ntrials) epoched
    if data.ndim == 2:
        data = data[:, :, None]
    nch, ns, ntr = data.shape
    win, gap = 256, 128  # 1 s / 0.5 s at 256 Hz
    sos = butter(4, [1, 40], btype="band", fs=srate, output="sos")
    up, dn = 25, 32  # 256 -> 200

    xs, ys = [], []
    for t in range(ntr):
        seg_t = np.asarray(data[:, :, t], dtype=np.float64)
        if seg_t.shape[1] < win:
            continue
        starts = range(0, seg_t.shape[1] - win + 1, gap)
        for s0 in starts:
            buf = seg_t[:, s0:s0 + win]
            rows = []
            ok = True
            for p in idx:
                if p is None or not np.isfinite(xyz[p]).all():
                    rows.append(np.zeros(win))
                    continue
                rows.append(buf[p])
            seg = np.vstack(rows)  # (19, win)
            real = np.array([r for r, p in zip(seg, idx)
                             if p is not None and np.isfinite(xyz[p]).all()])
            if real.size == 0:
                continue
            real = sosfiltfilt(sos, real, axis=1)
            # reject on real channels only (uV scale)
            if np.max(np.abs(real)) > 2000 or np.min(np.std(real, axis=1)) < 1e-2:
                continue
            real = resample_poly(real, up, dn, axis=1)  # (n_real, 200)
            out = np.zeros((19, 200))
            k = 0
            for r_i, p in enumerate(idx):
                if p is None or not np.isfinite(xyz[p]).all():
                    continue
                out[r_i] = real[k]
                k += 1
            sd = out.std(axis=1, keepdims=True) + 1e-6
            out = (out - out.mean(axis=1, keepdims=True)) / sd
            xs.append(out.astype(np.float16))
            ys.append(lab)

    if not xs:
        print(f"{sub}: no windows (group={group} cond={cond})", flush=True)
        return None
    if len(xs) > max_win:
        sel = np.linspace(0, len(xs) - 1, max_win).round().astype(int)
        xs = [xs[i] for i in sel]
        ys = [ys[i] for i in sel]
    x = np.stack(xs)
    y = np.array(ys, dtype=np.int64)
    np.savez_compressed(wsub, x=x, y=y)
    try:
        os.remove(local)  # free ~68MB raw after caching windows
    except OSError:
        pass
    print(f"{sub}: {len(xs)} windows label={lab}({group}) cond={cond} "
          f"chans={n_ok}/19 trials={ntr}", flush=True)
    return sub, x, y


class _FakeCL:
    """Adapter when fields were saved flat (no EEG struct)."""
    def __init__(self, m):
        self._m = m

    def __getattr__(self, k):
        return self._m[k.lower()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-win", type=int, default=900)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(functools.partial(process_subject, s, args.max_win)): s
                for s in SUBJECTS}
        for fut, s in futs.items():
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"sub{s}: worker error {e}", flush=True)
                r = None
            if r is not None:
                results.append(r)

    if not results:
        print("MISO PREPROCESS FAILED: no subjects", flush=True)
        return
    # resume-safe emit: include any cached wsub subjects too
    allx, ally, allg = [], [], []
    seen = set()
    for sub, x, y in results:
        seen.add(sub)
        allx.append(x)
        ally.append(y)
        allg.append(np.full(len(y), sub))
    for f in sorted(os.listdir(WCACHE)):
        if not f.startswith("wsub-"):
            continue
        sub = f[5:-4]
        if sub in seen:
            continue
        d = np.load(os.path.join(WCACHE, f), allow_pickle=True)
        allx.append(d["x"])
        ally.append(d["y"])
        allg.append(np.full(len(d["y"]), sub))
    x = np.concatenate(allx)
    y = np.concatenate(ally)
    groups = np.concatenate(allg)
    np.savez_compressed(OUT_NPZ, x=x, y=y, groups=groups)
    n_sub = len(set(groups.tolist()))
    n_pos = int((y == 1).sum())
    print(f"MISO PREPROCESS DONE: {n_sub} subjects, {len(y)} windows "
          f"(miso {n_pos} / control {len(y) - n_pos}) -> {OUT_NPZ}", flush=True)


if __name__ == "__main__":
    main()
