#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds006036 (photic-stimulation EEG, AD/FTD/control).

Same 88-subject cohort as ds004504 (AD / FTD / control) but the input modality is
eyes-open EEG during intermittent photic stimulation (5/10/15/20 Hz strobe blocks,
task-photomark). Each subject has one short EEGLAB .set recording at 500 Hz whose
19 channels are already the canonical 10-20 set. Diagnosis label from
participants.tsv Group column, same convention as ds004504:
C=control(0), A=alzheimer(1), F=ftd(2).

Photic segmentation: 'PHOTO <n>Hz' annotations mark stimulation-block starts; a
block runs to the next PHOTO marker, the next 'boundary' annotation, or the end
of the recording. 1 s windows, per-window z-score, bandpass 0.5-45 Hz, resample
200 Hz, float16. Per-subject wincache npy resume survives network flaps.
Requires src/preprocess_amphetamine.py in the same directory for the DNS
fallback helper (hotspot resolver flaps).

Usage:
  python3 src/preprocess_photic.py --workers 1 --max-win-per-rec 300
"""
import argparse, csv, io, os, re, sys, time, urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_amphetamine import (  # noqa: E402
    S3, fetch, _install_dns_fallback,
)

DS = "ds006036"
OUT = "data/processed_unified/photic.npz"
WORKDIR = "data/raw/ds006036"
CACHE_DIR = "data/raw/ds006036_wincache"
CANON = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]
LABEL_MAP = {"C": 0, "A": 1, "F": 2}
LABELS = ["control", "alzheimer", "ftd"]
FS = 200
WIN = FS  # 1 s windows
PHOTO_RE = re.compile(r"PHOTO\s*(\d+)\s*Hz", re.IGNORECASE)


def load_group_map():
    txt = fetch(S3 + f"{DS}/participants.tsv").decode()
    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
    m = {}
    for r in rows:
        sub = r["participant_id"].strip()
        grp = r.get("Group", "").strip().upper()
        if grp in LABEL_MAP:
            m[sub] = LABEL_MAP[grp]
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
        if not (k.endswith("task-photomark_eeg.set") and "/eeg/" in k
                and "derivatives/eeglab/" in k):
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
    wins = []
    conds = []
    try:
        open(local_set, "wb").write(fetch(S3 + set_key, timeout=300))
        open(local_fdt, "wb").write(fetch(S3 + set_key[:-4] + ".fdt", timeout=300))
        raw = mne.io.read_raw_eeglab(local_set, preload=True, verbose="ERROR")
        ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
        renames = {o: n for o, n in ALIAS.items() if o in raw.ch_names}
        if renames:
            raw.rename_channels(renames)
        present = [c for c in CANON if c in raw.ch_names]
        if len(present) != 19:
            return sub, label, 0, f"only {len(present)}/19 channels"
        raw.pick(present)
        raw.reorder_channels(CANON)
        raw.filter(0.5, 45.0, verbose="ERROR")
        raw.resample(FS, verbose="ERROR")
        data = raw.get_data().astype(np.float32)  # (19, T)
        T = data.shape[1]
        dur = T / FS
        anns = sorted(((a["onset"], a["description"]) for a in raw.annotations),
                      key=lambda t: t[0])
        starts = [(t, PHOTO_RE.search(d).group(1)) for t, d in anns
                  if PHOTO_RE.search(d)]
        if not starts:
            return sub, label, 0, "no PHOTO markers"
        # EEGLAB 'boundary' events fire every ~0.2-0.5s inside blocks (verified
        # on sub-001: 5Hz@2.92s has a boundary at 3.00s) — they are NOT block
        # ends. A block runs to the next PHOTO marker; the last block ends at
        # 'RESET condition' if present, else recording end.
        reset = [t for t, d in anns if d.strip().upper().startswith("RESET")]
        segs = []
        for i, (t0, freq) in enumerate(starts):
            ends = [dur] + [t for t, _ in starts[i + 1:]]
            ends += [t for t in reset if t > t0]
            seg_end = min(ends)
            if seg_end - t0 >= 1.0:
                segs.append((t0, seg_end, freq))
        for t0, t1, freq in segs:
            s0, s1 = int(t0 * FS), min(int(t1 * FS), T)
            for w0 in range(s0, s1 - WIN + 1, WIN):
                wins.append(data[:, w0:w0 + WIN])
                conds.append(freq)
        if not wins:
            return sub, label, 0, "no photic windows"
        if len(wins) > 300:
            idx = np.linspace(0, len(wins) - 1, 300).astype(int)
            wins = [wins[i] for i in idx]
            conds = [conds[i] for i in idx]
        seg = np.stack(wins)  # (n,19,WIN)
        mu = seg.mean(axis=2, keepdims=True)
        sd = seg.std(axis=2, keepdims=True) + 1e-6
        seg = (seg - mu) / sd
        wins = seg.astype(np.float16)
        np.save(cache_path, wins)
        from collections import Counter
        return sub, label, wins, None, dict(Counter(conds))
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
    print(f"recordings: {len(tasks)} (from {len(recs)} photomark recs)", flush=True)

    xs, ys, groups = [], [], []
    subj_index = {}
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, t): t for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            if len(res) == 4:
                sub, label, wins, err = res
                conds = {}
            else:
                sub, label, wins, err, conds = res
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
                  f"conds={conds} ({time.time()-t0:.0f}s)", flush=True)

    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    g = np.concatenate(groups, axis=0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, x=x, y=y, groups=g)
    print(f"saved {OUT}: x={x.shape} y={np.bincount(y).tolist()} "
          f"subjects={len(subj_index)}", flush=True)


if __name__ == "__main__":
    main()
