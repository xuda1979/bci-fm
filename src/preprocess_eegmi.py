#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds004362 (EEG Motor Movement/Imagery,
the PhysioNet eegmmidb 109-subject BIDS conversion).

Task: imagined left-fist vs imagined right-fist (canonical 2-class MI
benchmark). Imagery runs are 4, 8, 12 (TASK2; T1 = left fist, T2 = right
fist; T0 = fixation rest, excluded). Real-movement runs (3, 7, 11) are NOT
used so the task stays purely imaginative.

64ch 10-05 montage covers the 19 canonical 10-20 channels directly
(mixed-case names: Fc5, Cz, ...). Files are small embedded-data EEGLAB
.set (~5 MB). 160 Hz -> bandpass 0.5-45 -> 200 Hz -> z-score per 1 s
window, float16. 3 windows per event (onset, +1 s, +2 s; blocks are
~4.2 s). Per-recording wincache npy resume survives network flaps.
Requires src/preprocess_amphetamine.py in the same directory for the DNS
fallback helper.

Usage:
  python3 src/preprocess_eegmi.py --workers 2
"""
import argparse, csv, io, os, re, sys, time, urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_amphetamine import (  # noqa: E402
    S3, fetch, _install_dns_fallback,
)

DS = "ds004362"
OUT = "data/processed_unified/eegmi.npz"
WORKDIR = "data/raw/ds004362"
CACHE_DIR = "data/raw/ds004362_wincache"
CANON = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]
FS = 200
WIN = FS  # 1 s windows
RUNS = [4, 8, 12]  # imagined left/right fist (TASK2)
WIN_PER_EVENT = 3


def s3_list_all(prefix):
    keys, token = [], None
    while True:
        url = S3 + f"?list-type=2&prefix={prefix}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = fetch(url).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            break
        token = m.group(1)
    return keys


def list_imagery_tasks():
    """[(sub, run, set_key, events_key)] for runs 4/8/12 of every subject."""
    keys = s3_list_all(f"{DS}/")
    sets = [k for k in keys
            if re.search(r"sub-[^/]+/eeg/.*task-motion_run-(4|8|12)_eeg\.set$", k)]
    evts = {re.sub(r"_eeg\.set$", "_events.tsv", k) for k in sets}
    have_evt = set(s3_list_all(f"{DS}/")) if False else None  # placeholder
    out = []
    for k in sorted(sets):
        sub = re.search(r"(sub-[^/]+)/", k).group(1)
        run = int(re.search(r"run-(\d+)_eeg\.set", k).group(1))
        ek = re.sub(r"_eeg\.set$", "_events.tsv", k)
        out.append((sub, run, k, ek))
    return out


def parse_events(txt):
    """Return [(onset_sec, class)] with class 0=T1 left, 1=T2 right."""
    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
    out = []
    for r in rows:
        v = (r.get("value") or "").strip()
        if not (v.startswith("TASK") and v[-2:] in ("T1", "T2")):
            continue
        onset = float(r["onset"])
        out.append((onset, 0 if v.endswith("T1") else 1))
    return out


def process_one(args):
    sub, run, set_key, evt_key = args
    import mne
    mne.set_log_level("ERROR")
    os.makedirs(WORKDIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    _install_dns_fallback()
    cache_path = os.path.join(CACHE_DIR, f"{sub}_run{run}.npy")
    if os.path.exists(cache_path):
        payload = np.load(cache_path, allow_pickle=True)
        return sub, payload["x"], payload["y"], None
    local = os.path.join(WORKDIR, os.path.basename(set_key))
    try:
        try:
            ev = parse_events(fetch(S3 + evt_key).decode())
        except Exception as e:  # noqa: BLE001
            return sub, None, None, f"events: {type(e).__name__}: {e}"
        if not ev:
            return sub, None, None, "no T1/T2 events"
        download_to_file(S3 + set_key, local)
        raw = mne.io.read_raw_eeglab(local, preload=True, verbose="ERROR")
        up = {c.upper(): c for c in raw.ch_names}
        missing = [c for c in CANON if c.upper() not in up]
        if missing:
            return sub, None, None, f"missing {missing}"
        raw.rename_channels({up[c.upper()]: c for c in CANON})
        raw.pick(CANON)
        raw.reorder_channels(CANON)
        raw.filter(0.5, 45.0, verbose="ERROR")
        raw.resample(FS, verbose="ERROR")
        data = raw.get_data().astype(np.float32)  # (19, T)
        T = data.shape[1]
        wins, labs = [], []
        for onset, lab in ev:
            s0 = int(onset * FS)
            for w in range(WIN_PER_EVENT):
                a = s0 + w * WIN
                if a < 0 or a + WIN > T:
                    break
                seg = data[:, a:a + WIN]
                mu, sd = seg.mean(axis=1, keepdims=True), seg.std(axis=1, keepdims=True) + 1e-6
                wins.append((seg - mu) / sd)
                labs.append(lab)
        if not wins:
            return sub, None, None, "no windows in range"
        x = np.stack(wins).astype(np.float16)
        y = np.array(labs, dtype=np.int64)
        np.savez(cache_path, x=x, y=y)
        return sub, x, y, None
    except Exception as e:  # noqa: BLE001
        return sub, None, None, f"{type(e).__name__}: {e}"
    finally:
        try:
            os.remove(local)
        except OSError:
            pass


def download_to_file(url, path, timeout=1800):
    import urllib.request
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    _install_dns_fallback()
    tasks = list_imagery_tasks()
    subs = sorted({t[0] for t in tasks})
    print(f"imagery recordings: {len(tasks)} from {len(subs)} subjects", flush=True)

    xs, ys, groups = [], [], []
    subj_index = {}
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, t): t for t in tasks}
        for fut in as_completed(futs):
            sub, x, y, err = fut.result()
            done += 1
            if err:
                print(f"[{done}/{len(tasks)}] FAIL {sub}: {err}", flush=True)
                continue
            if sub not in subj_index:
                subj_index[sub] = len(subj_index)
            xs.append(x)
            ys.append(y)
            groups.append(np.full(len(y), subj_index[sub], dtype=np.int64))
            print(f"[{done}/{len(tasks)}] {sub} n={len(y)} "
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
