#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds003004 (guided imagery imagined-emotion EEG).

34 subjects; EEGLAB .set/.fdt, 224-channel cap, 256 Hz (verified sub-01 header:
srate=256, nbchan=224, pnts=1154304; fdt size = 224*1154304*4 exactly).
MNE cannot read these .set files ("truncated") -> read header via scipy.io.loadmat
and stream .fdt directly (float32, column-major (nbchan, pnts) = sample blocks).
Task: imagined-emotion VALENCE 2-class — positive episodes (awe, joy, happy, love,
compassion, relief, excite/excitement) vs negative (frustration, anger, sad,
fear, jealousy, grief, disgust). Episode structure in events.tsv:
'enter' -> emotion marker (~0.07 s later) -> press/press1 -> 'exit'; sample column
is n/a everywhere -> all timing from onset (seconds).
Windows: 1 s @ native 256 Hz, hop 0.5 s, bandpass 1-40, resample_poly 25/32 -> 200 Hz,
19 canonical channels via xyz-coordinate mapping validated in
logs/ds003004/check_mapping.py (sign conv (-1,-1,1), mean cos 0.993, all > 0.92).

Usage: python3 src/preprocess_ieem.py [--workers N] [--max-win-per-ep K]
Output: data/processed_unified/ieem.npz  {x: (N,19,200) f32, y: (N,) i8,
groups: (N,) i16 subject ids, emo: (N,) i16 emotion class index}
"""
import argparse
import functools
import itertools
import os
import sys
import time
import urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_amphetamine import S3, fetch, _install_dns_fallback  # noqa: E402
import scipy.io as sio  # noqa: E402
from scipy.signal import butter, sosfiltfilt, resample_poly  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

RAW = "data/raw/ds003004"
OUT_NPZ = "data/processed_unified/ieem.npz"
CACHE = os.path.join(RAW, "wincache")

CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4",
         "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]

# 19 target positions x,y,z (m) for cos-similarity matching (same template as check_mapping.py)
POS19 = {
    "Fp1": (-0.33, 0.85, 0.42), "Fp2": (0.33, 0.85, 0.42),
    "F7": (-0.78, 0.42, 0.12), "F3": (-0.42, 0.55, 0.55), "Fz": (0.0, 0.6, 0.72),
    "F4": (0.42, 0.55, 0.55), "F8": (0.78, 0.42, 0.12),
    "T7": (-0.92, 0.0, -0.05), "C3": (-0.55, 0.0, 0.62), "Cz": (0.0, 0.0, 0.8),
    "C4": (0.55, 0.0, 0.62), "T8": (0.92, 0.0, -0.05),
    "P7": (-0.72, -0.55, 0.0), "P3": (-0.45, -0.55, 0.55), "Pz": (0.0, -0.6, 0.68),
    "P4": (0.45, -0.55, 0.55), "P8": (0.72, -0.55, 0.0),
    "O1": (-0.32, -0.85, 0.28), "O2": (0.32, -0.85, 0.28),
}

# emotion marker -> (valence, emo index). 1=positive, 0=negative
EMO = {
    "awe": 1, "joy": 1, "happy": 1, "happiness": 1, "love": 1,
    "compassion": 1, "content": 1, "contentment": 1, "relief": 1,
    "excite": 1, "excitement": 1,
    "frustration": 0, "anger": 0, "sad": 0, "sadness": 0, "fear": 0,
    "jealousy": 0, "grief": 0, "disgust": 0,
}
EMO_NAMES = sorted(EMO.keys())


def match_19(subject_pos):
    """subject_pos: dict name->(x,y,z) from electrodes.tsv; return list of
    19 subject channel names aligned to CANON (or None entry).
    Coordinate sign convention varies per subject (montage_report.json:
    sub-01 (-1,-1,1), sub-04 (-1,1,1), sub-05 (1,1,1), sub-07 (1,-1,1)...),
    so run the 8-sign search per subject and keep the convention with the
    best injective match quality."""
    names = list(subject_pos.keys())
    P = np.array([subject_pos[n] for n in names], float)
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    C = np.array([[POS19[c] for c in CANON]], float)[0]
    C = C / np.linalg.norm(C, axis=1, keepdims=True)

    best = None  # (mean_cos, out_list)
    for sx, sy, sz in itertools.product([1, -1], repeat=3):
        Q = P * np.array([sx, sy, sz], float)
        S = Q @ C.T  # (n_el, 19) cosine sims
        out = [None] * 19
        used = set()
        cos = []
        for j in range(19):
            i = int(S[:, j].argmax())
            if S[i, j] > 0.92 and i not in used:
                out[j] = names[i]
                used.add(i)
                cos.append(float(S[i, j]))
        score = float(np.mean(cos)) if cos else -1.0
        if best is None or score > best[0]:
            best = (score, out)
    return best[1]


def parse_events(ev_tsv_path):
    """Return list of (emotion_name, t_mark_s, t_exit_s) from events.tsv.
    Structure: enter -> emotion marker -> press... -> exit. Timing in SECONDS
    from the onset column (sample column is n/a in this dataset)."""
    rows = []
    with open(ev_tsv_path) as f:
        header = f.readline().rstrip("\n").split("\t")
        vi = header.index("value") if "value" in header else 6
        oi = header.index("onset") if "onset" in header else 0
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) <= max(vi, oi):
                continue
            try:
                t = float(c[oi])
            except ValueError:
                continue
            rows.append((t, c[vi]))
    episodes = []
    cur_emo = None      # emotion name
    cur_mark = None     # emotion marker onset (s)
    for t, v in rows:
        if v == "enter":
            cur_emo, cur_mark = None, None
        elif v in EMO:
            cur_emo, cur_mark = v, t
        elif v == "exit":
            if cur_emo is not None and cur_mark is not None:
                episodes.append((cur_emo, cur_mark, t))
            cur_emo, cur_mark = None, None
    return episodes


def process_subject(sub, max_win=60):
    """sub: 'sub-01' ... Returns (sub_idx, x (n,19,200), y (n,), emo (n,)) or None."""
    sub_idx = int(sub.split("-")[1])
    # per-subject window cache: restart-safe AND lets us delete the ~1.3GB raw fdt
    wsub = os.path.join(CACHE, f"wsub-{sub}.npz")
    if os.path.exists(wsub):
        d = np.load(wsub)
        print(f"{sub}: wsub cache {len(d['y'])} windows", flush=True)
        return int(d["g"]), d["x"], d["y"], d["e"]
    tag = sub
    set_local = os.path.join(CACHE, f"{tag}_eeg.set")
    fdt_local = os.path.join(CACHE, f"{tag}_eeg.fdt")
    ev_local = os.path.join(CACHE, f"{tag}_events.tsv")
    el_local = os.path.join(CACHE, f"{tag}_electrodes.tsv")
    base = f"{S3}ds003004/{sub}/eeg/{sub}_task-ImaginedEmotion"

    def dl(url, local, min_size=1000):
        """Download url->local atomically unless a valid local copy exists."""
        if os.path.exists(local) and os.path.getsize(local) >= min_size:
            return
        # low-disk guard: only gate actual downloads (fdt ~0.7-1.3GB); cached
        # subjects process locally and FREE space, so must not be blocked here
        st = os.statvfs(RAW)
        free_gb = st.f_bavail * st.f_frsize / 1e9
        if free_gb < 2.5:
            print(f"{sub}: low disk {free_gb:.1f}GB free, aborting run", flush=True)
            raise SystemExit("low disk")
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
                print(f"{sub}: retry {a+1} {url} {e}", flush=True)
                time.sleep(3 + 3 * a)

    try:
        dl(f"{base}_events.tsv", ev_local)
        dl(f"{base}_electrodes.tsv", el_local)
        dl(f"{base}_eeg.fdt", fdt_local, min_size=10_000_000)
        dl(f"{base}_eeg.set", set_local, min_size=1_000_000)
    except Exception as e:  # noqa: BLE001
        print(f"{sub}: fetch failed {e}", flush=True)
        return None

    # electrode positions -> 19 canonical channel names
    subj_pos = {}
    with open(el_local) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        ni = hdr.index("name")
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 4:
                continue
            try:
                subj_pos[c[ni]] = (float(c[1]), float(c[2]), float(c[3]))
            except ValueError:
                pass
    ch_names = match_19(subj_pos)
    if sum(x is None for x in ch_names) > 3:
        print(f"{sub}: only {19 - sum(x is None for x in ch_names)}/19 matched, skip", flush=True)
        return None

    episodes = parse_events(ev_local)
    n_pos = sum(1 for e, a, b in episodes if EMO[e] == 1)
    n_neg = len(episodes) - n_pos
    if n_pos < 3 or n_neg < 3:
        print(f"{sub}: too few episodes pos={n_pos} neg={n_neg}", flush=True)
        return None

    # .set header via scipy (MNE refuses these files)
    m = sio.loadmat(set_local, squeeze_me=False, struct_as_record=False)
    EEG = m["EEG"][0, 0]
    sf = int(np.asarray(EEG.srate).ravel()[0])
    nbchan = int(np.asarray(EEG.nbchan).ravel()[0])
    pnts = int(np.asarray(EEG.pnts).ravel()[0])
    if sf != 256:
        print(f"{sub}: unexpected sfreq {sf}", flush=True)
        return None
    # chanlocs labels come as "['A1']" strings -> clean
    cl = EEG.chanlocs
    labels = []
    for i in range(cl.shape[1]):
        lab = str(cl[0, i].labels).strip("[]'\" ")
        labels.append(lab)
    if len(labels) != nbchan:
        print(f"{sub}: label count {len(labels)} != nbchan {nbchan}", flush=True)
        return None
    idx_of = {}
    for i, lab in enumerate(labels):
        idx_of.setdefault(lab, i)
    picks = []
    for cn, sn in zip(CANON, ch_names):
        if sn is None or sn not in idx_of:
            picks.append(None)
        else:
            picks.append(idx_of[sn])
    n_ok = sum(p is not None for p in picks)
    if n_ok < 16:
        print(f"{sub}: <16 chan resolved ({n_ok}/19)", flush=True)
        return None

    expected = nbchan * pnts * 4
    fsize = os.path.getsize(fdt_local)
    if fsize != expected:
        print(f"{sub}: fdt size {fsize} != expected {expected}", flush=True)
        return None

    win, gap = 256, 128  # 1 s window, 0.5 s hop @ 256 Hz
    sos = butter(4, [1, 40], btype="band", fs=sf, output="sos")
    up, dn = 25, 32     # 256 -> 200 Hz
    xs, ys, es = [], [], []
    with open(fdt_local, "rb") as fh:
        for emo, t0, t1 in episodes:
            val = EMO[emo]
            s0, s1 = int(t0 * sf), min(int(t1 * sf), pnts)
            dur = s1 - s0
            if dur < win:
                continue
            n_avail = (dur - win) // gap + 1
            n_w = min(n_avail, max_win)
            for w in range(n_w):
                st = s0 + w * gap
                fh.seek(st * nbchan * 4)
                buf = np.frombuffer(fh.read(nbchan * win * 4), dtype="<f4")
                if buf.size < nbchan * win:
                    break
                buf = buf.reshape(win, nbchan).T  # (nbchan, win)
                # filter/reject on REAL channels only: zero-filled None picks
                # would trip the flatness check for every window
                real = np.vstack([buf[p].astype(np.float32) for p in picks
                                  if p is not None])
                real = sosfiltfilt(sos, real, axis=1)
                # fdt stores microvolts (measured absmax ~241 uV): reject
                # >2 mV artifacts (2000 uV) and near-flat channels (<0.01 uV std)
                if np.max(np.abs(real)) > 2000 or np.min(np.std(real, axis=1)) < 1e-2:
                    continue
                real = resample_poly(real, up, dn, axis=1)  # -> (n_real, 200)
                if real.shape[1] < 200:
                    continue
                real = real[:, :200]
                seg = np.zeros((19, 200), np.float32)
                ri = 0
                for i, p in enumerate(picks):
                    if p is not None:
                        seg[i] = real[ri]
                        ri += 1
                # per-window per-channel z-score, float16 (matches pdio contract)
                mu = seg.mean(axis=1, keepdims=True)
                sd = seg.std(axis=1, keepdims=True) + 1e-6
                xs.append(((seg - mu) / sd).astype(np.float16))
                ys.append(val)
                es.append(EMO_NAMES.index(emo) if emo in EMO_NAMES else -1)
    if not xs:
        print(f"{sub}: no windows", flush=True)
        return None
    print(f"{sub}: {len(xs)} windows pos={sum(ys)} neg={len(ys)-sum(ys)} "
          f"chans={n_ok}/19", flush=True)
    X, Y, E = np.stack(xs), np.array(ys, np.int8), np.array(es, np.int16)
    # per-subject window cache is durable: raw fdt/set are re-downloadable
    np.savez(wsub, g=np.int16(sub_idx), x=X, y=Y, e=E)
    for p in (fdt_local, set_local):
        try:
            os.remove(p)
        except OSError:
            pass
    return sub_idx, X, Y, E


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-win", type=int, default=60, help="max windows per episode")
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    _install_dns_fallback()

    pfile = os.path.join(RAW, "participants.tsv")
    if not os.path.exists(pfile):
        with open(pfile, "wb") as fh:
            fh.write(fetch(f"{S3}ds003004/participants.tsv"))
    import pandas as pd
    parts = pd.read_csv(pfile, sep="\t")
    subs = [f"sub-{s:02d}" for s in sorted(parts["participant_id"].str[-2:].astype(int))]
    print(f"subjects: {len(subs)}", flush=True)

    allx, ally, allg, alle = [], [], [], []
    fn = functools.partial(process_subject, max_win=args.max_win)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(fn, subs):
            if res is None:
                continue
            g, x, y, e = res
            allx.append(x); ally.append(y); allg.append(np.full(len(y), g, np.int16)); alle.append(e)
    if not allx:
        print("NO DATA"); sys.exit(1)
    X = np.concatenate(allx); Y = np.concatenate(ally)
    G = np.concatenate(allg); E = np.concatenate(alle)
    np.savez(OUT_NPZ, x=X, y=Y, groups=G, emo=E)
    n_pos, n_neg = int((Y == 1).sum()), int((Y == 0).sum())
    print(f"IEEM PREPROCESS DONE: {X.shape} subjects={len(set(G.tolist()))} "
          f"pos={n_pos} neg={n_neg} -> {OUT_NPZ}", flush=True)
