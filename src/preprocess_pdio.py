#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds004584 (PD vs control, eyes-open resting EEG).

Narayanan Lab (Univ. of Iowa), 100 PD + 49 healthy controls, single continuous
eyes-open resting recording (task-Rest) per subject, 63ch BrainVision-referenced
to Pz at 500 Hz, ~4.7 min. Label from participants.tsv GROUP column:
Control=0, PD=1.

Channel handling: the 63ch cap montage lacks Pz (Pz was the recording
reference); synthesize Pz = mean(CPz, POz) as in the ds007020 mortality task.
Other 18 canonical channels are present natively. 1 s windows, per-window
z-score, bandpass 0.5-45 Hz, resample 200 Hz, float16. Per-subject wincache
npy resume survives network flaps. Requires src/preprocess_amphetamine.py in
the same directory for the DNS fallback helper.

Usage:
  python3 src/preprocess_pdio.py --workers 2 --max-win-per-rec 300
"""
import argparse, csv, io, os, re, sys, time, urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_amphetamine import (  # noqa: E402
    S3, fetch, _install_dns_fallback,
)

DS = "ds004584"
OUT = "data/processed_unified/pdio.npz"
WORKDIR = "data/raw/ds004584"
CACHE_DIR = "data/raw/ds004584_wincache"
CANON = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz"]
FS = 200
WIN = FS  # 1 s windows


def load_group_map():
    txt = fetch(S3 + f"{DS}/participants.tsv").decode()
    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
    m = {}
    for r in rows:
        sub = r["participant_id"].strip()
        grp = r.get("GROUP", "").strip().lower()
        if grp == "control":
            m[sub] = 0
        elif grp == "pd":
            m[sub] = 1
    return m


def list_recordings():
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
        if not (k.endswith("task-Rest_eeg.set") and "/eeg/" in k):
            continue
        mm = re.search(r"(sub-[^/]+)/eeg/", k)
        if mm:
            out.append((mm.group(1), k))
    return out


def process_one(args):
    sub, set_key, label = args
    import mne
    mne.set_log_level("ERROR")
    os.makedirs(WORKDIR, exist_ok=True)
    _install_dns_fallback()
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{sub}.npy")
    if os.path.exists(cache_path):
        wins = np.load(cache_path)
        return sub, label, wins, None
    base = os.path.basename(set_key)[:-4]  # strip .set
    local_set = os.path.join(WORKDIR, base + ".set")
    local_fdt = os.path.join(WORKDIR, base + ".fdt")
    try:
        open(local_set, "wb").write(fetch(S3 + set_key, timeout=300))
        open(local_fdt, "wb").write(fetch(S3 + set_key[:-4] + ".fdt", timeout=300))
        raw = mne.io.read_raw_eeglab(local_set, preload=True, verbose="ERROR")
        # case-insensitive match to canonical names (native names are already
        # mixed-case proper, but don't trust it)
        lower_map = {c.lower(): c for c in raw.ch_names}
        renames = {o: CANON[i] for i, c in enumerate(CANON)
                   for o in [lower_map.get(c.lower())] if o and o != CANON[i]}
        if renames:
            raw.rename_channels(renames)
        # Pz was the physical reference; synthesize from CPz/POz (mortality recipe)
        pz = None
        if "CPz" in raw.ch_names and "POz" in raw.ch_names:
            raw.load_data()
            cpz = raw.get_data(picks=["CPz"])
            poz = raw.get_data(picks=["POz"])
            pz = (cpz + poz) / 2.0
        present = [c for c in CANON if c in raw.ch_names]
        if len(present) != 18:
            return sub, label, None, f"only {len(present)}/18 base channels"
        raw.pick(present)
        raw.reorder_channels(CANON)
        raw.filter(0.5, 45.0, verbose="ERROR")
        raw.resample(FS, verbose="ERROR")
        data = raw.get_data().astype(np.float32)  # (18, T)
        if pz is not None:
            # resample synthesized channel to data length via linear interpolation
            n_old = pz.shape[1]
            n_new = data.shape[1]
            if n_old != n_new:
                x_old = np.linspace(0.0, 1.0, n_old, endpoint=False)
                x_new = np.linspace(0.0, 1.0, n_new, endpoint=False)
                pz = np.stack([np.interp(x_new, x_old, pz[0])])
            data = np.concatenate([data, pz], axis=0)  # (19, T)
        else:
            return sub, label, None, "CPz/POz missing, cannot synthesize Pz"
        T = data.shape[1]
        wins = []
        for w0 in range(0, T - WIN + 1, WIN):
            wins.append(data[:, w0:w0 + WIN])
        if not wins:
            return sub, label, None, "no windows"
        if len(wins) > 300:
            idx = np.linspace(0, len(wins) - 1, 300).astype(int)
            wins = [wins[i] for i in idx]
        seg = np.stack(wins)  # (n,19,WIN)
        mu = seg.mean(axis=2, keepdims=True)
        sd = seg.std(axis=2, keepdims=True) + 1e-6
        seg = (seg - mu) / sd
        wins = seg.astype(np.float16)
        np.save(cache_path, wins)
        return sub, label, wins, None
    except Exception as e:  # noqa: BLE001
        return sub, label, None, f"{type(e).__name__}: {e}"
    finally:
        for p in (local_set, local_fdt):
            try:
                os.remove(p)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    args = ap.parse_args()

    _install_dns_fallback()
    gmap = load_group_map()
    recs = list_recordings()
    tasks = [(sub, key, gmap[sub]) for sub, key in recs if sub in gmap]
    print(f"recordings: {len(tasks)} (from {len(recs)} Rest recs)", flush=True)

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
