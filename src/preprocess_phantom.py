#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds006921 (high-density resting EEG of
phantom limb pain).

38 subjects, g.tec 63-ch cap @ 2400 Hz, EEGLAB .set with embedded data
(no .fdt). Label from participants.tsv: PLP = Amputee==1 & Pain==1 (13),
HC = Amputee==0 & Pain==0 (19); the 6 painless amputees are excluded
(ambiguous intermediate group). Task: PLP vs healthy control from
eyes-closed resting EEG, grouped 5-fold CV by subject.

Streaming: download one .set (~420 MB) at a time directly to disk (chunked,
never fully in RAM), read with mne.read_raw_eeglab, keep the 19 canonical
10-20 channels (file uses uppercase names: FP1->Fp1, FZ->Fz, ...), bandpass
0.5-45 Hz, resample 200 Hz, z-score per 1 s window, delete raw immediately.
Cap 3 EYESCLOSED recordings per subject (some have up to 8 across sessions)
and 300 windows per recording. Per-recording wincache npy resume survives
network flaps. Requires src/preprocess_amphetamine.py in the same directory
for the DNS fallback helper (hotspot resolver flaps).

Usage:
  python3 src/preprocess_phantom.py --workers 1 --max-recs-per-subj 3
"""
import argparse, csv, io, os, re, sys, time, urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_amphetamine import (  # noqa: E402
    S3, fetch, _install_dns_fallback,
)

DS = "ds006921"
OUT = "data/processed_unified/phantom.npz"
WORKDIR = "data/raw/ds006921"
CACHE_DIR = "data/raw/ds006921_wincache"
CANON = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]
FS = 200
WIN = FS  # 1 s windows


def load_label_map():
    txt = fetch(S3 + f"{DS}/participants.tsv").decode()
    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
    m = {}
    for r in rows:
        sub = r["participant_id"].strip()
        try:
            amp = int(r["Amputee"].strip())
            pain = int(r["Pain"].strip())
        except (ValueError, KeyError):
            continue
        if amp == 1 and pain == 1:
            m[sub] = 1  # phantom limb pain
        elif amp == 0 and pain == 0:
            m[sub] = 0  # healthy control
        # painless amputees (amp=1, pain=0) excluded
    return m


def list_eyesclosed_recordings():
    keys = []
    token = None
    while True:
        url = S3 + f"?list-type=2&prefix={DS}/&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = fetch(url).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            break
        token = m.group(1)
    out = []
    for k in keys:
        if not (k.endswith("_eeg.set") and "task-EYESCLOSED" in k):
            continue
        mm = re.search(r"(sub-[^/]+)/", k)
        if mm:
            out.append((mm.group(1), k))
    out.sort()
    # cap recordings per subject for per-subject balance
    per = {}
    capped = []
    for sub, k in out:
        n = per.get(sub, 0)
        if n < 3:
            capped.append((sub, k))
            per[sub] = n + 1
    return capped


def download_to_file(url, path, timeout=1800):
    """Stream a large file straight to disk (avoid holding it in RAM)."""
    import urllib.request
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)


def process_one(args):
    sub, set_key, label = args
    import mne
    mne.set_log_level("ERROR")
    os.makedirs(WORKDIR, exist_ok=True)
    _install_dns_fallback()
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{sub}_{os.path.basename(set_key)[:40]}.npy")
    if os.path.exists(cache_path):
        wins = np.load(cache_path)
        return sub, label, wins, None
    local = os.path.join(WORKDIR, os.path.basename(set_key))
    wins = []
    try:
        download_to_file(S3 + set_key, local)
        # lazy load: pick 19 channels BEFORE materializing data (~250MB peak
        # instead of ~800MB for all 63 ch @ 2400 Hz)
        raw = mne.io.read_raw_eeglab(local, preload=False, verbose="ERROR")
        # legacy 10-20 names (T3/T4/T5/T6) -> modern (T7/T8/P7/P8), then
        # case-insensitive match (files use FP1/FZ/PZ uppercase-Z forms).
        # This 128ch montage has no T7/T8: mid-temporal sites are labeled
        # TP7/TP8, so fall back to those.
        ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
        FALLBACK = {"T7": "TP7", "T8": "TP8"}
        up = {c.upper(): c for c in raw.ch_names}

        def resolve(c):
            for cand in (c, ALIAS.get(c, c), FALLBACK.get(c, c)):
                if cand.upper() in up:
                    return cand
            return None

        missing = [c for c in CANON if resolve(c) is None]
        if missing:
            return sub, label, 0, f"missing {missing}"
        raw.rename_channels({up[resolve(c).upper()]: c for c in CANON})
        raw.pick(CANON)
        raw.load_data()
        raw.reorder_channels(CANON)
        raw.filter(0.5, 45.0, verbose="ERROR")
        raw.resample(FS, verbose="ERROR")
        data = raw.get_data().astype(np.float32)  # (19, T)
        T = data.shape[1]
        n = min(T // WIN, 300)
        if n <= 0:
            return sub, label, 0, "too short"
        idx = np.linspace(0, T - WIN, n).astype(int)
        seg = np.stack([data[:, i:i + WIN] for i in idx])  # (n,19,WIN)
        mu = seg.mean(axis=2, keepdims=True)
        sd = seg.std(axis=2, keepdims=True) + 1e-6
        seg = (seg - mu) / sd
        wins = seg.astype(np.float16)
        np.save(cache_path, wins)
        return sub, label, wins, None
    except Exception as e:  # noqa: BLE001
        return sub, label, None, f"{type(e).__name__}: {e}"
    finally:
        try:
            os.remove(local)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-recs-per-subj", type=int, default=3)
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    args = ap.parse_args()

    _install_dns_fallback()
    lmap = load_label_map()
    recs = list_eyesclosed_recordings()
    tasks = [(sub, key, lmap[sub]) for sub, key in recs if sub in lmap]
    n_plp = sum(1 for t in tasks if t[2] == 1)
    print(f"recordings: {len(tasks)} from {len({t[0] for t in tasks})} subjects "
          f"(PLP recs={n_plp}, HC recs={len(tasks) - n_plp})", flush=True)

    xs, ys, groups = [], [], []
    subj_index = {}
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, t): t for t in tasks}
        for fut in as_completed(futs):
            sub, label, wins, err = fut.result()
            done += 1
            if err:
                print(f"[{done}/{len(tasks)}] FAIL {sub}: {err}", flush=True)
                continue
            if sub not in subj_index:
                subj_index[sub] = len(subj_index)
            xs.append(wins)
            ys.append(np.full(len(wins), label, dtype=np.int64))
            groups.append(np.full(len(wins), subj_index[sub], dtype=np.int64))
            print(f"[{done}/{len(tasks)}] {sub} lab={label} n={len(wins)} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    g = np.concatenate(groups, axis=0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, x=x, y=y, groups=g)
    print(f"saved {OUT}: x={x.shape} y={np.bincount(y).tolist()} "
          f"subjects={len(subj_index)}", flush=True)


if __name__ == "__main__":
    main()
