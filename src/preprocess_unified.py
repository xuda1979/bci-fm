"""Unified multi-dataset EEG preprocessor for CBraMod multi-task finetuning.

Maps heterogeneous public datasets onto a COMMON representation so a single
backbone + task-specific heads can consume them:

  * 19 channels (CBraMod's standard 10-20 montage), channels absent in a
    source dataset are zero-filled (with a per-epoch channel mask note).
  * 200 Hz, fixed window length (default 30 s = 6000 samples = 30 patches).
  * per-epoch per-channel z-score.
  * one .npz per (dataset, subject) with arrays:
        X   float32 [n, 19, n_times]
        y   int64   [n]            dataset-local class index
        meta json: {dataset, task, labels, sfreq, n_times, subjects}

Supported datasets (all free & public on PhysioNet):
  sleep_edf   physionet sleep-edfx sleep-cassette  -> 5-class sleep staging
              (Wake, N1, N2, N3, REM) from Fpz-Cz / Pz-Oz @ 100 Hz
  chbmit      CHB-MIT scalp EEG                     -> seizure vs background
              (binary) from variable bipolar channels @ 256 Hz
  eegmmidb    (already processed) MI 4-class -> handled by existing pipeline

Add a dataset by implementing a `process_<name>()` function returning epoch
arrays and registering it in DATASETS.

Usage:
  python3 src/preprocess_unified.py --dataset sleep_edf \
      --data-dir data/raw/sleep_edf --out-dir data/processed_unified \
      --limit 10
"""
import argparse
import glob
import json
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

# CBraMod 19-channel standard montage (no trailing dots)
CBRAMOD_19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
              "T7", "C3", "Cz", "C4", "T8",
              "P7", "P3", "Pz", "P4", "P8",
              "O1", "O2"]
CH_INDEX = {c: i for i, c in enumerate(CBRAMOD_19)}

TARGET_SFREQ = 200
WIN_SEC = 30.0                      # window for sleep staging
WIN_LEN = int(TARGET_SFREQ * WIN_SEC)   # 6000 samples
SEIZ_WIN_SEC = 4.0                  # short window for seizure (matches CHB-MIT lit)
SEIZ_WIN_LEN = int(TARGET_SFREQ * SEIZ_WIN_SEC)   # 800 samples


# ---------------------------------------------------------------------------
# common helpers
# ---------------------------------------------------------------------------
def resample_to_target(X, sfreq_old):
    from math import gcd
    from scipy.signal import resample_poly
    if int(round(sfreq_old)) == TARGET_SFREQ:
        return X.astype(np.float32)
    g = gcd(TARGET_SFREQ, int(round(sfreq_old)))
    up, down = TARGET_SFREQ // g, int(round(sfreq_old)) // g
    return resample_poly(X, up, down, axis=-1).astype(np.float32)


def zscore(X):
    mu = X.mean(axis=-1, keepdims=True)
    sd = X.std(axis=-1, keepdims=True) + 1e-6
    return (X - mu) / sd


def _canon_elec(n):
    """Canonicalise an electrode name: 'FP1'->'Fp1', 'C3..'->'C3'."""
    n = n.replace("EEG", "").replace(" ", "").replace(".", "")
    return n.strip().capitalize().replace("Fp", "Fp")


def _source_positions(src_names, mont_pos):
    """Return {raw_idx: (x,y) or None} by parsing each channel name.

    Bipolar channels ('FP1-F7', 'Fpz-Cz') are placed at the mean of the
    two constituent electrodes; a single electrode uses its own position.
    Unknown names -> None.
    """
    pos = {}
    for i, name in enumerate(src_names):
        parts = [_canon_elec(p) for p in name.replace("EEG", "").split("-")]
        xs = [mont_pos[p] for p in parts if p in mont_pos]
        pos[i] = tuple(np.mean(xs, axis=0)) if xs else None
    return pos


def map_to_19ch(raw, src_names):
    """Map arbitrary source montage onto CBraMod's 19-ch grid.

    For each of the 19 target electrodes, pick the source channel whose
    3D position is nearest (spatial broadcast).  This lets a 2-channel
    sleep montage or a 23-channel bipolar CHB-MIT montage feed the same
    backbone.  Returns (pick_idx[19], have[19]) where pick_idx[i] is the
    raw channel index used for target i, or -1 if no valid source exists.
    """
    import mne
    from mne.channels import make_standard_montage
    mont = make_standard_montage("standard_1020")
    ch_pos = mont.get_positions()["ch_pos"]
    mont_pos = {k: np.array(v[:2], dtype=np.float64) for k, v in ch_pos.items()}

    src_pos = _source_positions(src_names, mont_pos)
    valid_src = {i: p for i, p in src_pos.items() if p is not None}

    pick_idx, have = [], []
    for tgt in CBRAMOD_19:
        tpos = mont_pos.get(tgt)
        if tpos is None or not valid_src:
            pick_idx.append(-1)
            have.append(False)
            continue
        best_i, best_d = -1, 1e9
        for i, p in valid_src.items():
            d = float(np.linalg.norm(tpos - np.array(p)))
            if d < best_d:
                best_d, best_i = d, i
        pick_idx.append(best_i)
        have.append(best_i >= 0)
    return pick_idx, have


def n_windows(raw, win_len=WIN_LEN):
    """Number of non-overlapping windows available in a raw recording."""
    sf = raw.info["sfreq"]
    sf = sf[0] if hasattr(sf, "__len__") else sf
    n_t = int(raw.n_times * TARGET_SFREQ / sf)
    return n_t // win_len


def build_selected_windows(raw, pick_idx, win_ids, win_len=WIN_LEN, dtype=np.float16):
    """Materialise ONLY the requested windows; return [len(win_ids), 19, win_len].

    Resamples only the (few) source channels that the 19-ch grid maps onto,
    and writes directly in `dtype` (float16) to stay well under memory budget.
    """
    sf = raw.info["sfreq"]
    sf = sf[0] if hasattr(sf, "__len__") else sf
    # unique source channels needed
    src_needed = sorted({s for s in pick_idx if s >= 0})
    data = raw.get_data(picks=src_needed)        # [n_src, n_times]
    res = resample_to_target(data, sf)           # [n_src, n_t@200Hz]
    src_row = {s: i for i, s in enumerate(src_needed)}
    X = np.zeros((len(win_ids), len(CBRAMOD_19), win_len), dtype=dtype)
    for tgt_i, src_i in enumerate(pick_idx):
        if src_i < 0:
            continue
        row = res[src_row[src_i]]
        for k, w in enumerate(win_ids):
            X[k, tgt_i] = row[w * win_len:(w + 1) * win_len]
    return X


# ---------------------------------------------------------------------------
# Sleep-EDF (sleep staging, 5-class)
# ---------------------------------------------------------------------------
SLEEP_LABELS = ["Wake", "N1", "N2", "N3", "REM"]
SLEEP_MAP = {
    "Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
    "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4,
}


def process_sleep_edf(data_dir, out_dir, limit=None, max_per_class=None):
    import mne
    mne.set_log_level("ERROR")
    psgs = sorted(glob.glob(os.path.join(data_dir, "*PSG.edf")))
    if limit:
        psgs = psgs[:limit]
    done = 0
    for psg in psgs:
        rec = os.path.basename(psg).split("-")[0]              # e.g. SC4001E0
        # hypnogram: same rec stem but hypnogram suffix letter differs
        hyps = glob.glob(os.path.join(data_dir, rec[:6] + "*Hypnogram.edf"))
        if not hyps:
            print(f"  {rec}: no hypnogram, skip", flush=True)
            continue
        hyp = hyps[0]
        raw = mne.io.read_raw_edf(psg, preload=True, verbose="ERROR")
        ann = mne.read_annotations(hyp)

        pick_idx, have = map_to_19ch(raw, raw.ch_names)
        win_sec = WIN_LEN / TARGET_SFREQ
        n_win = n_windows(raw)                                 # cheap count
        y = np.full(n_win, -1, dtype=np.int64)

        # assign each window the stage that covers its midpoint
        for a in ann:
            lab = SLEEP_MAP.get(a["description"])
            if lab is None:
                continue
            start, dur = a["onset"], a["duration"]
            for w in range(n_win):
                mid = w * win_sec + win_sec / 2
                if start <= mid < start + dur:
                    y[w] = lab
        valid_ids = np.where(y >= 0)[0]
        if len(valid_ids) == 0:
            print(f"  {rec}: 0 valid windows, skip", flush=True)
            continue
        # cap BEFORE materialising, so we only build the windows we keep
        keep_ids, keep_y = cap_indices(valid_ids, y[valid_ids], max_per_class)
        X = build_selected_windows(raw, pick_idx, keep_ids)    # float16 [k,19,6000]
        X = zscore(X.astype(np.float32)).astype(np.float16)
        y = keep_y
        subj = rec[:6]                                         # SC4001
        out = os.path.join(out_dir, f"{subj}_sleep.npz")
        meta = {"dataset": "sleep_edf", "task": "sleep_stage5",
                "labels": SLEEP_LABELS, "sfreq": TARGET_SFREQ,
                "n_times": WIN_LEN, "subject": subj,
                "channels_present": int(sum(have)),
                "win_sec": win_sec}
        # float16 keeps each subject well under the memory budget
        np.savez_compressed(out, X=X.astype(np.float16), y=y, meta=json.dumps(meta))
        counts = {SLEEP_LABELS[i]: int((y == i).sum()) for i in range(5)}
        print(f"  {rec}: {n_win} win -> {len(valid_ids)} valid -> {X.shape}, {counts}",
              flush=True)
        done += 1
    return done


def cap_indices(ids, y, max_per_class, seed=42):
    """Balanced subsample of window ids by class (returns ids, y)."""
    if not max_per_class:
        return np.asarray(ids), np.asarray(y)
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        pos = np.where(y == c)[0]
        if len(pos) > max_per_class:
            pos = rng.choice(pos, max_per_class, replace=False)
        keep.append(pos)
    keep = np.sort(np.concatenate(keep))
    return np.asarray(ids)[keep], np.asarray(y)[keep]


def cap_per_class(X, y, max_per_class, seed=42):
    """Balanced subsample: keep at most max_per_class windows per class."""
    if not max_per_class:
        return X, y
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    return X[keep], y[keep]


# ---------------------------------------------------------------------------
# CHB-MIT (seizure vs background, binary)
# ---------------------------------------------------------------------------
CHB_LABELS = ["background", "seizure"]


def _parse_chb_summary(seizure_txt):
    """Parse CHB-MIT 'chbXX-summary.txt' -> {(file,): [(start,end), ...]}."""
    import re
    events = {}
    cur = None
    with open(seizure_txt) as f:
        for line in f:
            m = re.search(r"File Name:\s*(\S+)", line)
            if m:
                cur = os.path.basename(m.group(1))
                events.setdefault(cur, [])
            ms = re.search(r"Seizure(?:\s+\d+)? Start Time:\s*(\d+) seconds", line)
            me = re.search(r"Seizure(?:\s+\d+)? End Time:\s*(\d+) seconds", line)
            if ms:
                events[cur].append([int(ms.group(1)), None])
            if me and events.get(cur) and events[cur][-1][1] is None:
                events[cur][-1][1] = int(me.group(1))
    return events


def process_chbmit(data_dir, out_dir, limit=None, max_per_class=None):
    import mne
    mne.set_log_level("ERROR")
    subj_dirs = sorted(glob.glob(os.path.join(data_dir, "chb*")))
    if limit:
        subj_dirs = subj_dirs[:limit]
    done = 0
    for sd in subj_dirs:
        subj = os.path.basename(sd)
        summ = glob.glob(os.path.join(sd, "*-summary.txt"))
        events = _parse_chb_summary(summ[0]) if summ else {}
        edfs = sorted(glob.glob(os.path.join(sd, "*.edf")))
        all_X, all_y = [], []
        for edf in edfs:
            fname = os.path.basename(edf)
            try:
                raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
            except Exception as e:
                print(f"    {fname}: read fail {e}", flush=True)
                continue
            # CHB-MIT is 23-channel bipolar; use common 10-20 subset present
            raw.rename_channels({c: c.rstrip(".") for c in raw.ch_names})
            pick_idx, have = map_to_19ch(raw, raw.ch_names)
            win_sec = SEIZ_WIN_SEC
            n_win = n_windows(raw, win_len=SEIZ_WIN_LEN)
            y = np.zeros(n_win, dtype=np.int64)        # 0 background
            for (s, e) in events.get(fname, []):
                if e is None:
                    continue
                for w in range(n_win):
                    mid = w * win_sec + win_sec / 2
                    if s <= mid < e:
                        y[w] = 1
            # cap before materialising (seizure windows are rare; keep all
            # positives + capped background), then build only kept windows
            keep_ids, keep_y = cap_indices(np.arange(n_win), y, max_per_class)
            X = build_selected_windows(raw, pick_idx, keep_ids,
                                       win_len=SEIZ_WIN_LEN)
            all_X.append(zscore(X.astype(np.float32)).astype(np.float16))
            all_y.append(keep_y)
        if not all_X:
            print(f"  {subj}: no data", flush=True)
            continue
        X = np.concatenate(all_X)
        y = np.concatenate(all_y)
        out = os.path.join(out_dir, f"{subj}_seizure.npz")
        meta = {"dataset": "chbmit", "task": "seizure_binary",
                "labels": CHB_LABELS, "sfreq": TARGET_SFREQ,
                "n_times": WIN_LEN, "subject": subj, "win_sec": win_sec}
        np.savez_compressed(out, X=X, y=y, meta=json.dumps(meta))
        print(f"  {subj}: {X.shape}, seizure={int(y.sum())}/{len(y)}", flush=True)
        done += 1
    return done


# ---------------------------------------------------------------------------
# OpenNeuro ds004504 (Alzheimer's / FTD / control, 3-class diagnosis)
#   88 subjects, native 19-ch 10-20 @ 500 Hz, eyes-closed resting EEG.
# ---------------------------------------------------------------------------
AD_LABELS = ["control", "alzheimer", "ftd"]
AD_MAP = {"C": 0, "A": 1, "F": 2}


def process_ds004504(data_dir, out_dir, limit=None, max_per_class=None):
    import csv
    import mne
    mne.set_log_level("ERROR")
    part = os.path.join(data_dir, "participants.tsv")
    rows = list(csv.DictReader(open(part), delimiter="\t"))
    grp = {r["participant_id"]: r.get("Group", "") for r in rows}
    sets = sorted(glob.glob(os.path.join(data_dir, "sub-*", "eeg",
                                         "*_task-eyesclosed_eeg.set")))
    if limit:
        sets = sets[:limit]
    done = 0
    for st in sets:
        sid = os.path.basename(st).split("_")[0]          # sub-001
        g = grp.get(sid)
        label = AD_MAP.get(g)
        if label is None:
            print(f"  {sid}: unknown group {g}, skip", flush=True)
            continue
        try:
            raw = mne.io.read_raw_eeglab(st, preload=True, verbose="ERROR")
        except Exception as e:
            print(f"  {sid}: read fail {e}", flush=True)
            continue
        pick_idx, have = map_to_19ch(raw, raw.ch_names)
        win_sec = WIN_LEN / TARGET_SFREQ
        n_win = n_windows(raw)
        if n_win == 0:
            continue
        y = np.full(n_win, label, dtype=np.int64)         # every window has label
        keep_ids, keep_y = cap_indices(np.arange(n_win), y, max_per_class)
        X = build_selected_windows(raw, pick_idx, keep_ids)
        X = zscore(X.astype(np.float32)).astype(np.float16)
        out = os.path.join(out_dir, f"{sid}_ad.npz")
        meta = {"dataset": "ds004504", "task": "dementia3",
                "labels": AD_LABELS, "sfreq": TARGET_SFREQ,
                "n_times": WIN_LEN, "subject": sid, "group": g,
                "channels_present": int(sum(have)), "win_sec": win_sec}
        np.savez_compressed(out, X=X, y=keep_y, meta=json.dumps(meta))
        print(f"  {sid} ({g}): {n_win} win -> {X.shape}", flush=True)
        done += 1
    return done


DATASETS = {
    "sleep_edf": process_sleep_edf,
    "chbmit": process_chbmit,
    "ds004504": process_ds004504,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="data/processed_unified")
    ap.add_argument("--limit", type=int, default=None,
                    help="process at most N subjects/records")
    ap.add_argument("--max-per-class", type=int, default=400,
                    help="balanced cap of windows per class (0 = no cap)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mpc = args.max_per_class or None
    n = DATASETS[args.dataset](args.data_dir, args.out_dir, args.limit, mpc)
    print(f"\nDONE: {n} {args.dataset} records -> {args.out_dir}")


if __name__ == "__main__":
    main()
