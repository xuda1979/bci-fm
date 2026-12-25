#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds007181 (zoster-associated neuralgia, ZAN).

66 subjects (34 healthy control / 32 zoster-associated neuralgia). Each has a
full-night PSG sleep EDF (~400 MB, 25 ch @ 1024 Hz). This adds a genuinely new
disease category to the benchmark: post-herpetic / zoster-associated
neuropathic pain. Label from participants.tsv `group`: HC=0, ZAN=1.

Channels in the PSG EDF (referenced): Fp1-M2, Fp2-M1, F3-M2, F4-M1, F7-M2,
F8-M1, C3-M2, C4-M1, T3-M2, T4-M1, T5-M2, T6-M1, P3-M2, P4-M1, O1-M2, O2-M1,
Fz, Cz, Pz (+EOG/EMG/MISC). All 19 canonical 10-20 channels are present once we
strip the -M1/-M2 reference and rename T3/T4/T5/T6 -> T7/T8/P7/P8.

Streaming: download EDF per subject, keep the 19 canonical channels, bandpass
0.5-45 Hz, resample 200 Hz, z-score per 1 s window, take up to --max-win-per-rec
windows spread across the recording, delete raw immediately. Per-subject parts
in *_parts/ for resumable assembly.

Usage:
  python3 src/preprocess_ds007181.py --workers 2 --max-win-per-rec 300
  python3 src/preprocess_ds007181.py --assemble-only
"""
import argparse, csv, io, os, re, sys, time, urllib.parse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_amphetamine import S3, fetch, _install_dns_fallback  # noqa: E402

DS = "ds007181"
OUT = "data/processed_unified/zoster.npz"
PARTS = "data/processed_unified/zoster_parts"
WORKDIR = "data/raw/ds007181"
CANON = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]
# EDF label -> canonical
RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
LABEL_MAP = {"HC": 0, "ZAN": 1}
FS = 200
WIN = FS  # 1 s windows
MAX_SEC = 1800  # crop to first 30 min of the night (memory-safe; >>300 windows)


def load_group_map():
    txt = fetch(S3 + f"{DS}/participants.tsv").decode()
    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
    m = {}
    for r in rows:
        sub = r["participant_id"].strip()
        lab = r.get("group", "").strip()
        if lab in LABEL_MAP:
            m[sub] = LABEL_MAP[lab]
    return m


def list_edf():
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
        if not k.endswith("_eeg.edf"):
            continue
        mm = re.search(r"(sub-[^/]+)/", k)
        if mm:
            out.append((mm.group(1), k))
    return out


def _canon(name):
    """Map an EDF channel label to a canonical 10-20 name or None."""
    n = name.strip()
    # strip reference suffix -M1 / -M2 / -A1 / -A2 / -Ref etc.
    n = re.split(r"[-_ ]", n)[0]
    n = RENAME.get(n, n)
    return n if n in CANON else None


def process_one(args):
    sub, edf_key, label, max_win = args
    import mne
    mne.set_log_level("ERROR")
    os.makedirs(WORKDIR, exist_ok=True)
    os.makedirs(PARTS, exist_ok=True)
    part = os.path.join(PARTS, f"{sub}.npz")
    if os.path.exists(part):
        d = np.load(part)
        return sub, label, d["wins"], None
    local = os.path.join(WORKDIR, os.path.basename(edf_key))
    try:
        open(local, "wb").write(fetch(S3 + edf_key, timeout=900))
        # Full-night EDFs are ~400 MB (~2.9 GB preloaded at 1024 Hz x 25ch);
        # load lazily, keep only the 19 canonical channels, and crop to the first
        # MAX_SEC of the night before loading to stay within the shared memory pool.
        raw = mne.io.read_raw_edf(local, preload=False, verbose="ERROR")
        pick_map = {}
        for ch in raw.ch_names:
            c = _canon(ch)
            if c and c not in pick_map:
                pick_map[c] = ch
        if len(pick_map) != 19:
            missing = [c for c in CANON if c not in pick_map]
            return sub, label, 0, f"only {len(pick_map)}/19 channels missing {missing}"
        picks = [pick_map[c] for c in CANON]
        raw.pick(picks)
        raw.rename_channels({pick_map[c]: c for c in CANON})
        raw.reorder_channels(CANON)
        dur = raw.n_times / raw.info["sfreq"]
        raw.crop(0, min(dur, MAX_SEC))
        raw.load_data()
        raw.filter(0.5, 45.0, verbose="ERROR")
        raw.resample(FS, verbose="ERROR")
        data = raw.get_data().astype(np.float32)  # (19, T)
        T = data.shape[1]
        n = min(T // WIN, max_win)
        if n <= 0:
            return sub, label, 0, "too short"
        idx = np.linspace(0, T - WIN, n).astype(int)
        seg = np.stack([data[:, i:i + WIN] for i in idx])  # (n,19,WIN)
        mu = seg.mean(axis=2, keepdims=True)
        sd = seg.std(axis=2, keepdims=True) + 1e-6
        seg = ((seg - mu) / sd).astype(np.float16)
        np.savez_compressed(part, wins=seg)
        return sub, label, seg, None
    except Exception as e:  # noqa: BLE001
        return sub, label, None, f"{type(e).__name__}: {e}"
    finally:
        try:
            os.remove(local)
        except OSError:
            pass


def assemble():
    parts = sorted(f for f in os.listdir(PARTS) if f.endswith(".npz"))
    xs, ys, gs = [], [], []
    gmap = {}
    gmap_label = {}
    for f in parts:
        sub = f[:-4]
        d = np.load(os.path.join(PARTS, f))
        wins = d["wins"]
        lab = d["label"][0] if "label" in d else None
        if wins is None or len(wins) == 0:
            continue
        if lab is None:
            continue
        if sub not in gmap:
            gmap[sub] = len(gmap)
        xs.append(wins)
        ys.append(np.full(len(wins), int(lab), dtype=np.int64))
        gs.append(np.full(len(wins), gmap[sub], dtype=np.int64))
    x = np.concatenate(xs, 0)
    y = np.concatenate(ys, 0)
    g = np.concatenate(gs, 0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, x=x, y=y, groups=g)
    print(f"saved {OUT}: x={x.shape} y={np.bincount(y).tolist()} subjects={len(gmap)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.assemble_only:
        assemble()
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    _install_dns_fallback()
    gmap = load_group_map()
    edfs = list_edf()
    tasks = [(sub, key, gmap[sub], args.max_win_per_rec)
             for sub, key in edfs if sub in gmap]
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"recordings: {len(tasks)} (of {len(edfs)} edf, {len(gmap)} labelled)",
          flush=True)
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
            # keep label alongside wins for assembly
            np.savez_compressed(os.path.join(PARTS, f"{sub}.npz"),
                                wins=wins, label=np.array([label]))
            print(f"[{done}/{len(tasks)}] {sub} lab={label} n={len(wins)} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    assemble()


if __name__ == "__main__":
    main()
