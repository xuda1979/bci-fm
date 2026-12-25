#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds004151 (childhood obesity / weight status).

57 preadolescents (9-10 y) performing a stop-signal inhibitory-control task;
label = weight status from participants.tsv `WS`: N-O (non-obese) = 0,
O (obese) = 1  -> 30 non-obese vs 27 obese.  This adds a genuinely NEW axis to
the benchmark: a metabolic / body-composition state (childhood obesity) rather
than a neurologic or psychiatric diagnosis.

Data: EEGLAB .set with EMBEDDED data (128 BioSemi electrodes E1..E128 with 3D
positions, 500 Hz, ~840 s), one file per subject (~435 MB).  We download the
single .set per subject, map to the 19 canonical 10-20 sites by nearest 3D
unit-vector (greedy distinct, same helper as preprocess_anxiety.py), bandpass
1-40 Hz, resample 200 Hz, z-score per 1 s window, spread up to
--max-win-per-rec windows, then delete raw.  Peak disk ~1 file/worker.

Output data/processed_unified/obesity.npz: x[n,19,200] float16, y, groups.

Usage:
  python3 src/preprocess_ds004151.py --workers 2 --max-win-per-rec 300
  python3 src/preprocess_ds004151.py --assemble-only
"""
import argparse
import os
import sys
import time
import urllib.parse
import urllib.request
import warnings
from math import gcd

import numpy as np

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_anxiety import iter_keys, download, map19, BASE  # noqa: E402
from preprocess_amphetamine import _install_dns_fallback  # noqa: E402

_install_dns_fallback()  # S3 DNS is flaky on this host; UDP fallback resolves reliably


def _install_scipy_loadmat_compat():
    """scipy>=1.18 dropped the uint16_codec kwarg that MNE 1.13 still passes."""
    import scipy.io as _sio
    _orig = _sio.loadmat
    if getattr(_orig, "_compat_wrapped", False):
        return

    def _loadmat(*a, **kw):
        kw.pop("uint16_codec", None)
        return _orig(*a, **kw)

    _loadmat._compat_wrapped = True
    _sio.loadmat = _loadmat
    try:
        from scipy.io.matlab import _mio5, _mio
        _mio5.loadmat = _loadmat
        _mio.loadmat = _loadmat
    except Exception:  # noqa: BLE001
        pass


_install_scipy_loadmat_compat()

DS = "ds004151"


def _fetch_tsv(key):
    """Fetch a tsv from THIS dataset (ds004151), not the anxiety module's DS."""
    url = f"{BASE}{DS}/{key}"
    txt = urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45).read().decode("utf-8")
    lines = [l for l in txt.splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split("\t")]
    rows = []
    for line in lines[1:]:
        p = line.split("\t")
        if len(p) == len(hdr):
            rows.append(dict(zip(hdr, [x.strip() for x in p])))
    return rows
OUT = "data/processed_unified/obesity.npz"
PARTS = "data/processed_unified/obesity_parts"
WORKDIR = "data/raw/ds004151"
CANON = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
         "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
TARGET_SFREQ = 200
WIN = TARGET_SFREQ  # 1 s windows
LABEL_MAP = {"N-O": 0, "O": 1}


def load_labels():
    rows = _fetch_tsv("participants.tsv")
    m = {}
    for r in rows:
        sub = r.get("participant_id", "").strip()
        ws = r.get("WS", "").strip()
        if sub and ws in LABEL_MAP:
            m[sub] = LABEL_MAP[ws]
    return m


def list_sets():
    keys = iter_keys(f"{DS}/")
    out = {}
    for k, _sz in keys:
        if k.endswith("_task-stop_eeg.set"):
            parts = k.split("/")
            if len(parts) >= 2 and parts[1].startswith("sub-"):
                out[parts[1]] = k
    return out


def _http_head_len(url):
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        cl = r.headers.get("Content-Length")
        return int(cl) if cl else None


def chunked_download(url, dst, chunk=8 << 20, retries=20):
    """Resumable ranged download; bulk single connections stall on this host."""
    total = _http_head_len(url)
    if total is None:
        return download(url, dst)  # fallback
    part = dst + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    stall = 0
    while have < total and stall < retries:
        end = min(have + chunk - 1, total - 1)
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0", "Range": f"bytes={have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if not data:
                stall += 1
                continue
            with open(part, "ab") as f:
                f.write(data)
            have += len(data)
            stall = 0
        except Exception:  # noqa: BLE001
            stall += 1
            time.sleep(2)
    if have >= total:
        os.replace(part, dst)
        return True
    return False


def process_one(args):
    sub, set_key, label, max_win = args
    import mne
    from scipy.signal import resample_poly, butter, sosfiltfilt
    mne.set_log_level("ERROR")
    os.makedirs(WORKDIR, exist_ok=True)
    os.makedirs(PARTS, exist_ok=True)
    part = os.path.join(PARTS, f"{sub}.npz")
    if os.path.exists(part):
        d = np.load(part)
        return sub, label, d["wins"], None
    local = os.path.join(WORKDIR, os.path.basename(set_key))
    try:
        if not chunked_download(BASE + set_key, local):
            return sub, label, None, "download failed"
        raw = mne.io.read_raw_eeglab(local, preload=True, verbose="ERROR")
        sf = float(raw.info["sfreq"])
        picks = map19(raw)
        if picks is None:
            return sub, label, None, "montage/map19 failed"
        X = raw.get_data(picks=picks).astype(np.float64)
        sos = butter(4, [1.0, min(40.0, sf / 2 - 1)], btype="bandpass",
                     fs=sf, output="sos")
        X = sosfiltfilt(sos, X, axis=1)
        sfi = int(round(sf))
        if sfi != TARGET_SFREQ:
            g = gcd(sfi, TARGET_SFREQ)
            X = resample_poly(X, TARGET_SFREQ // g, sfi // g, axis=1)
        T = X.shape[1]
        n = min(T // WIN, max_win)
        if n <= 0:
            return sub, label, None, "too short"
        idx = np.linspace(0, T - WIN, n).astype(int)
        seg = np.stack([X[:, i:i + WIN] for i in idx])  # (n,19,WIN)
        mu = seg.mean(axis=2, keepdims=True)
        sd = seg.std(axis=2, keepdims=True) + 1e-8
        seg = ((seg - mu) / sd).astype(np.float16)
        np.savez_compressed(part, wins=seg, label=np.array([label]))
        return sub, label, seg, None
    except Exception as e:  # noqa: BLE001
        return sub, label, None, f"{type(e).__name__}: {str(e)[:100]}"
    finally:
        try:
            os.remove(local)
        except OSError:
            pass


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
    ap.add_argument("--assemble-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.assemble_only:
        assemble()
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    labels = load_labels()
    sets = list_sets()
    tasks = [(sub, k, labels[sub], args.max_win_per_rec)
             for sub, k in sorted(sets.items()) if sub in labels]
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"recordings: {len(tasks)} (of {len(sets)} set, {len(labels)} labelled)",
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
