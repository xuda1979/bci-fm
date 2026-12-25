#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds005114 (acute mild traumatic brain injury).

91 subjects (Group 0 = mTBI 57, Group 1 = Control 34), one resting task-DPX
recording each. Data are EEGLAB .set/.fdt pairs (65 ch @ 500 Hz, float32,
channel-multiplexed frames). Full .fdt is ~285 MB; we range-fetch only the
first --sec seconds (~ (sec*500*65*4) bytes) per subject to stay disk-light,
parse channel order/srate from the small .set file, keep the 19 canonical
10-20 channels, bandpass 0.5-45 Hz, resample 200 Hz, z-score per 1 s window.

Adds a genuinely new disease category: mild traumatic brain injury (mTBI).

Label from participants.tsv `Group`: "0" (mTBI) -> 1, "1" (Control) -> 0.

Usage:
  python3 src/preprocess_ds005114.py --workers 2 --max-win-per-rec 300 --sec 180
  python3 src/preprocess_ds005114.py --assemble-only
"""
import argparse, csv, io, os, re, sys, time, urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_amphetamine import S3, _install_dns_fallback  # noqa: E402

DS = "ds005114"
OUT = "data/processed_unified/mtbi.npz"
PARTS = "data/processed_unified/mtbi_parts"
WORKDIR = "data/raw/ds005114"
CANON = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]
RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
# participants.json: Group "zero"=mTBI, "one"=Control
GROUP_MAP = {"0": 1, "1": 0}
FS = 200
WIN = FS  # 1 s windows


def _range_fetch(url, nbytes, timeout=120, retries=5):
    """Fetch the first nbytes of a resource via HTTP Range."""
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes-1}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if a == retries - 1:
                raise
            time.sleep(2 + 2 * a)
    return b""


def _fetch(url, timeout=120, retries=5):
    for a in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if a == retries - 1:
                raise
            time.sleep(2 + 2 * a)
    return b""


def load_group_map():
    txt = _fetch(S3 + f"{DS}/participants.tsv").decode()
    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
    m = {}
    for r in rows:
        sub = r["participant_id"].strip()
        g = r.get("Group", "").strip()
        if g in GROUP_MAP:
            m[sub] = GROUP_MAP[g]
    return m


def list_recordings():
    """Return list of (sub, set_key, fdt_key) for task-DPX EEG recordings."""
    keys = []
    token = None
    while True:
        url = S3 + f"?list-type=2&prefix={DS}/&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = _fetch(url).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            break
        token = m.group(1)
    sets = {}
    for k in keys:
        if "_task-DPX_eeg.set" in k:
            mm = re.search(r"(sub-[^/]+)/", k)
            if mm:
                sets[mm.group(1)] = k
        elif "_task-DPX_eeg.fdt" in k:
            pass
    out = []
    for sub, setk in sets.items():
        fdtk = setk[:-4] + ".fdt"
        out.append((sub, setk, fdtk))
    return sorted(out)


def _parse_set(raw):
    """Parse an EEGLAB .set (MATLAB v5) for srate and channel labels (ordered)."""
    import scipy.io as sio
    tmp = "/tmp/_ds5114_hdr.mat"
    open(tmp, "wb").write(raw)
    m = sio.loadmat(tmp, squeeze_me=True, struct_as_record=False)
    try:
        os.remove(tmp)
    except OSError:
        pass
    EEG = m["EEG"]
    srate = float(EEG.srate)
    labels = [str(c.labels).strip() for c in EEG.chanlocs]
    return srate, labels


def _canon(name):
    n = name.strip()
    n = RENAME.get(n, n)
    return n if n in CANON else None


def process_one(args):
    sub, set_key, fdt_key, label, max_win, sec = args
    os.makedirs(PARTS, exist_ok=True)
    part = os.path.join(PARTS, f"{sub}.npz")
    if os.path.exists(part):
        d = np.load(part)
        return sub, label, d["wins"], None
    try:
        set_raw = _fetch(S3 + set_key)
        srate, labels = _parse_set(set_raw)
        pick_map = {}
        for i, ch in enumerate(labels):
            c = _canon(ch)
            if c and c not in pick_map:
                pick_map[c] = i
        if len(pick_map) != 19:
            missing = [c for c in CANON if c not in pick_map]
            return sub, label, None, f"only {len(pick_map)}/19 channels missing {missing}"
        nchan = len(labels)
        nsamp = int(sec * srate)
        nbytes = nsamp * nchan * 4
        fdt_raw = _range_fetch(S3 + fdt_key, nbytes)
        avail = len(fdt_raw) // 4
        nframes = min(nsamp, avail // nchan)
        if nframes < srate:
            return sub, label, None, f"too short ({nframes} frames)"
        buf = np.frombuffer(fdt_raw[:nframes * nchan * 4], dtype="<f4")
        frames = buf.reshape(nframes, nchan)  # (T, nchan)
        picks = [pick_map[c] for c in CANON]
        data = frames[:, picks].T.astype(np.float32)  # (19, T) at srate
        # resample to FS via polyphase
        if abs(srate - FS) > 1e-3:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(int(srate), FS)
            up, down = FS // g, int(srate) // g
            data = resample_poly(data, up, down, axis=1).astype(np.float32)
        # bandpass 0.5-45 Hz
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, [0.5, 45.0], btype="band", fs=FS, output="sos")
        data = sosfiltfilt(sos, data, axis=1).astype(np.float32)
        T = data.shape[1]
        n = min(T // WIN, max_win)
        if n <= 0:
            return sub, label, None, "too short"
        idx = np.linspace(0, T - WIN, n).astype(int)
        seg = np.stack([data[:, i:i + WIN] for i in idx])  # (n,19,WIN)
        mu = seg.mean(axis=2, keepdims=True)
        sd = seg.std(axis=2, keepdims=True) + 1e-6
        seg = ((seg - mu) / sd).astype(np.float16)
        np.savez_compressed(part, wins=seg, label=np.array([label]))
        return sub, label, seg, None
    except Exception as e:  # noqa: BLE001
        return sub, label, None, f"{type(e).__name__}: {e}"


def assemble():
    parts = sorted(f for f in os.listdir(PARTS) if f.endswith(".npz"))
    xs, ys, gs = [], [], []
    gmap = {}
    for f in parts:
        sub = f[:-4]
        d = np.load(os.path.join(PARTS, f))
        wins = d["wins"]
        lab = d["label"][0] if "label" in d else None
        if wins is None or len(wins) == 0 or lab is None:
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
    ap.add_argument("--sec", type=int, default=180, help="seconds of data to range-fetch")
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.assemble_only:
        assemble()
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    _install_dns_fallback()
    gmap = load_group_map()
    recs = list_recordings()
    tasks = [(sub, setk, fdtk, gmap[sub], args.max_win_per_rec, args.sec)
             for sub, setk, fdtk in recs if sub in gmap]
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"recordings: {len(tasks)} (of {len(recs)} rec, {len(gmap)} labelled)",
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
            print(f"[{done}/{len(tasks)}] {sub} lab={label} n={len(wins)} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    assemble()


if __name__ == "__main__":
    main()
