#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds007020 (EEG mortality in Parkinson's disease).

94 PD patients, one ~4.7-min resting-state EEG each (500 Hz BrainVision,
63-ch BioSemi-style cap, CapTrak coords). Label = survival_status from
participants.tsv: 0=living (72), 1=deceased (22). Prognosis task: predict
mortality from resting EEG, grouped 5-fold CV by subject.

Streaming: download .vhdr/.eeg/.vmrk per recording (~35 MB), keep only the 19
canonical 10-20 channels, bandpass 0.5-45 Hz, resample 200 Hz, z-score per 1 s
window, delete raw immediately. Per-recording wincache npy resume survives
network flaps. Requires src/preprocess_amphetamine.py in the same directory
for the DNS fallback helper (hotspot resolver flaps).

Usage:
  python3 src/preprocess_mortality.py --workers 2 --max-win-per-rec 300
"""
import argparse, csv, io, os, re, sys, time, urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_amphetamine import (  # noqa: E402
    S3, fetch, _install_dns_fallback,
)

DS = "ds007020"
OUT = "data/processed_unified/mortality.npz"
WORKDIR = "data/raw/ds007020"
CACHE_DIR = "data/raw/ds007020_wincache"
CANON = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]
LABEL_MAP = {"living": 0, "deceased": 1}
FS = 200
WIN = FS  # 1 s windows


def load_survival_map():
    txt = fetch(S3 + f"{DS}/participants.tsv").decode()
    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
    m = {}
    for r in rows:
        sub = r["participant_id"].strip()
        lab = r.get("survival_status", "").strip()
        if lab in LABEL_MAP:
            m[sub] = LABEL_MAP[lab]
    return m


def list_rest_recordings():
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
        if not (k.endswith("_eeg.vhdr") and "task-rest" in k):
            continue
        mm = re.search(r"(sub-[^/]+)/", k)
        if mm:
            out.append((mm.group(1), k))
    return out


def process_one(args):
    sub, vhdr_key, label = args
    import mne
    mne.set_log_level("ERROR")
    os.makedirs(WORKDIR, exist_ok=True)
    _install_dns_fallback()
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{sub}.npy")
    if os.path.exists(cache_path):
        wins = np.load(cache_path)
        return sub, label, wins, None
    base = os.path.basename(vhdr_key)[:-5]  # ..._eeg
    local = {}
    wins = []
    try:
        for ext in (".vhdr", ".eeg", ".vmrk"):
            local[ext] = os.path.join(WORKDIR, base + ext)
            open(local[ext], "wb").write(fetch(S3 + vhdr_key[:-5] + ext,
                                               timeout=300))
        raw = mne.io.read_raw_brainvision(local[".vhdr"], preload=True,
                                          verbose="ERROR")
        present = [c for c in CANON if c in raw.ch_names]
        # ds007020 63-ch montage lacks Pz but has CPz/POz (its montage-neighbors):
        # synthesize Pz as their mean to keep the unified 19-ch layout.
        if "Pz" not in raw.ch_names and "CPz" in raw.ch_names and "POz" in raw.ch_names:
            for name, ref in (("CPz-Pz", "CPz"), ("POz-Pz", "POz")):
                if ref not in raw.ch_names:
                    raise RuntimeError(f"Pz synthesis needs {ref}")
            raw.load_data()
            import numpy as _np
            cpz = raw.get_data(picks=["CPz"])[0]
            poz = raw.get_data(picks=["POz"])[0]
            info = mne.create_info(["Pz"], raw.info["sfreq"], "eeg")
            synth = mne.io.RawArray((_np.asarray([cpz + poz]) / 2.0), info, verbose="ERROR")
            raw.add_channels([synth], force_update_info=True)
            present.append("Pz")
        if len(present) != 19:
            return sub, label, 0, f"only {len(present)}/19 channels"
        raw.pick(present)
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
        for p in local.values():
            try:
                os.remove(p)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    args = ap.parse_args()

    _install_dns_fallback()
    smap = load_survival_map()
    recs = list_rest_recordings()
    tasks = [(sub, key, smap[sub]) for sub, key in recs if sub in smap]
    print(f"recordings: {len(tasks)} (from {len(recs)} rest recs)", flush=True)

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
