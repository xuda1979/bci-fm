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


def build_selected_windows(raw, pick_idx, win_ids, win_len=WIN_LEN, dtype=np.float16,
                           src_dtype=np.float64):
    """Materialise ONLY the requested windows; return [len(win_ids), 19, win_len].

    Resamples only the (few) source channels that the 19-ch grid maps onto,
    and writes directly in `dtype` (float16) to stay well under memory budget.
    `src_dtype` lets callers read float32 (halves transient peak on multi-hour
    512 Hz recordings like Siena) without changing CHB behaviour (float64).
    """
    sf = raw.info["sfreq"]
    sf = sf[0] if hasattr(sf, "__len__") else sf
    src_needed = sorted({s for s in pick_idx if s >= 0})
    # raw.get_data() has no dtype kwarg in MNE 1.13; request float32 via
    # projection-free picks and cast down, to cap the transient peak.
    data = raw.get_data(picks=src_needed).astype(src_dtype)   # [n_src, n_times]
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


# ---------------------------------------------------------------------------
# Siena Scalp EEG (2nd focal-epilepsy corpus; cross-dataset seizure validation)
#   14 patients, 29-ch (PN10 20-ch) @ 512 Hz long-term recordings; per-patient
#   Seizures-list-PNXX.txt gives wall-clock (HH.MM.SS) registration + seizure
#   start/end times.  EDF meas_date == registration clock (verified PN00-1).
# ---------------------------------------------------------------------------
SIENA_LABELS = ["background", "seizure"]


def _hhmmss(s):
    """'19.58.36' or '16:13.23' -> seconds (int)."""
    s = s.replace(":", ".")
    h, m, sec = (int(x) for x in s.split("."))
    return h * 3600 + m * 60 + sec


def _parse_siena_seizures(list_txt):
    """(events, reg_ends) for a Seizures-list-PNXX.txt.

    events: {edf_basename: [(start_s, end_s), ...]}
    reg_ends: {edf_basename: last Registration end offset (s)} used to reject
    annotations whose seizure extends past the recording (bad PN00-3 data).

    Times are seconds since the first registration of each file.  Each block
    lists a Registration start clock plus Seizure start/end clocks; this
    pipeline is single-file (per-session) because the wall-clock offset is
    anchored to the file's first block.  Combined files (PN12-1.2.edf,
    PN10-4.5.6.edf) carry multiple registration blocks; we anchor each block
    to ITS OWN registration clock, and offset later blocks by
    (reg - first_reg) so seizures stay contiguous inside the combined EDF.
    """
    import re
    events = {}
    reg_ends = {}
    cur = None
    reg = None
    base = None
    for line in open(list_txt):
        m = re.search(r"File name:\s*(\S+)", line)
        if m:
            cur = os.path.basename(m.group(1))
            events.setdefault(cur, [])
        m = re.search(r"Registration start time:\s*(\S+)", line)
        if m:
            reg = _hhmmss(m.group(1))
        m = re.search(r"Registration end time:\s*(\S+)", line)
        if m and cur is not None:
            if not events[cur]:
                base = reg
            reg_ends[cur] = _hhmmss(m.group(1)) - base
        ms = re.search(r"Seizure start time:\s*(\S+)", line)
        me = re.search(r"Seizure end time:\s*(\S+)", line)
        if ms and reg is not None:
            # first seizure of a file anchors at t=0; later blocks (combined
            # files) shift by (their reg - file's first reg), assuming the EDF
            # stores sessions contiguously in list order
            if not events[cur]:
                base = reg
            events[cur].append([_hhmmss(ms.group(1)) - base, None])
        if me and events.get(cur) and events[cur][-1][1] is None:
            events[cur][-1][1] = _hhmmss(me.group(1)) - base
    return events, reg_ends


def process_siena(data_dir, out_dir, limit=None, max_per_class=None):
    import mne
    mne.set_log_level("ERROR")
    subj_dirs = sorted(glob.glob(os.path.join(data_dir, "PN*")))
    if limit:
        subj_dirs = subj_dirs[:limit]
    done = 0
    for sd in subj_dirs:
        subj = os.path.basename(sd)
        lists = glob.glob(os.path.join(sd, "Seizures-list*.txt"))
        events, reg_ends = _parse_siena_seizures(lists[0]) if lists else ({}, {})
        edfs = sorted(glob.glob(os.path.join(sd, "*.edf")))
        names = {os.path.basename(e) for e in edfs}
        # Siena annotations sometimes name files PN11-.edf (no recording id)
        for k in list(events):
            if k in names:
                continue
            stem = os.path.splitext(k)[0].rstrip("-")
            cand = [n for n in names if n.startswith(stem)]
            if len(cand) == 1:
                events[cand[0]] = events.pop(k)
                print(f"    {subj}: events key {k} -> {cand[0]}", flush=True)
        all_X, all_y = [], []
        for edf in edfs:
            fname = os.path.basename(edf)
            try:
                raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
            except Exception as e:
                print(f"    {fname}: read fail {e}", flush=True)
                continue
            pick_idx, have = map_to_19ch(raw, raw.ch_names)
            win_sec = SEIZ_WIN_SEC
            n_win = n_windows(raw, win_len=SEIZ_WIN_LEN)
            y = np.zeros(n_win, dtype=np.int64)
            evs = []
            for (s, e) in events.get(fname, []):
                if e is None:
                    continue
                # reject annotations beyond the actual recording; some Siena
                # lists mix sessions (PN00-3 seizure 4425s > 2520s duration)
                dur = raw.n_times / raw.info["sfreq"]
                if s >= dur or e > dur:
                    print(f"    {subj}/{fname}: drop impossible seizure "
                          f"[{s:.0f},{e:.0f}] vs dur {dur:.0f}s", flush=True)
                    continue
                evs.append((s, e))
            for (s, e) in evs:
                for w in range(n_win):
                    mid = w * win_sec + win_sec / 2
                    if s <= mid < e:
                        y[w] = 1
            keep_ids, keep_y = cap_indices(np.arange(n_win), y, max_per_class)
            X = build_selected_windows(raw, pick_idx, keep_ids,
                                       win_len=SEIZ_WIN_LEN, src_dtype=np.float32)
            all_X.append(zscore(X.astype(np.float32)).astype(np.float16))
            all_y.append(keep_y)
        if not all_X:
            print(f"  {subj}: no data", flush=True)
            continue
        X = np.concatenate(all_X)
        y = np.concatenate(all_y)
        out = os.path.join(out_dir, f"{subj}_seizure.npz")
        meta = {"dataset": "siena", "task": "seizure_binary",
                "labels": SIENA_LABELS, "sfreq": TARGET_SFREQ,
                "n_times": SEIZ_WIN_LEN, "subject": subj,
                "win_sec": win_sec}
        np.savez_compressed(out, X=X, y=y, meta=json.dumps(meta))
        print(f"  {subj}: {X.shape}, seizure={int(y.sum())}/{len(y)}", flush=True)
        done += 1
    return done


# ---------------------------------------------------------------------------
# OpenNeuro ds002778 (UC San Diego resting EEG, Parkinson's disease)
#   31 subjects (15 PD / 16 HC), 41-ch BDF (30 EEG + 8 EXG + Status) @ 512 Hz,
#   ~3 min eye-closed rest per session; PD subjects have ses-on / ses-off,
#   HC have ses-hc.  CC0 license.  Every window carries the subject's
#   diagnosis (PD vs control) -> diagnosis LOSO task like ds004504.
# ---------------------------------------------------------------------------
PD_LABELS = ["control", "parkinson"]
PD_MAP = {"hc": 0, "pd": 1}

DEP_LABELS = ["control", "current_mdd"]
DEP_SCID = {"Current MDD": 1,
            "Do not meet criterion for current or past MDD": 0}


def process_ds002778(data_dir, out_dir, limit=None, max_per_class=None):
    import mne
    mne.set_log_level("ERROR")
    part = os.path.join(data_dir, "participants.tsv")
    grp = {}
    if os.path.exists(part):
        import csv
        for r in csv.DictReader(open(part), delimiter="\t"):
            sid = r["participant_id"][4:]                  # strip "sub-"
            grp[sid] = "pd" if sid.startswith("pd") else "hc"
    subj_dirs = sorted(glob.glob(os.path.join(data_dir, "sub-*")))
    if limit:
        subj_dirs = subj_dirs[:limit]
    done = 0
    for sd in subj_dirs:
        sid = os.path.basename(sd)[4:]
        g = grp.get(sid, "pd" if sid.startswith("pd") else "hc")
        label = PD_MAP.get(g)
        if label is None:
            continue
        bdfs = sorted(glob.glob(os.path.join(sd, "ses-*", "eeg",
                                             "*_task-rest_eeg.bdf")))
        if not bdfs:
            print(f"  {sid}: no BDF, skip", flush=True)
            continue
        all_X = []
        n_win = 0
        for b in bdfs:
            try:
                raw = mne.io.read_raw_bdf(b, preload=False, verbose="ERROR")
            except Exception as e:
                print(f"    {os.path.basename(b)}: read fail {e}", flush=True)
                continue
            pick_idx, have = map_to_19ch(raw, raw.ch_names)
            w = n_windows(raw)
            y = np.full(w, label, dtype=np.int64)
            win_ids, _ = cap_indices(np.arange(w), y, max_per_class)
            if len(win_ids) == 0:
                continue
            X = build_selected_windows(raw, pick_idx, win_ids)
            all_X.append(zscore(X.astype(np.float32)).astype(np.float16))
            n_win += w
        if not all_X:
            print(f"  {sid}: no data", flush=True)
            continue
        X = np.concatenate(all_X)
        y = np.full(len(X), label, dtype=np.int64)
        out = os.path.join(out_dir, f"{sid}_parkinson.npz")
        meta = {"dataset": "ds002778", "task": "parkinson_binary",
                "labels": PD_LABELS, "sfreq": TARGET_SFREQ,
                "n_times": WIN_LEN, "subject": f"sub-{sid}", "group": g,
                "channels_present": int(sum(have)), "win_sec": WIN_LEN / TARGET_SFREQ}
        np.savez_compressed(out, X=X, y=y, meta=json.dumps(meta))
        print(f"  sub-{sid} ({g}): {n_win} win -> {X.shape}", flush=True)
        done += 1
    return done


def process_ds003490(data_dir, out_dir, limit=None, max_per_class=None,
                     out_tag="parkinson490"):
    """OpenNeuro ds003490 (Cavanagh PD, CC0): PD/CTL rest EEG, EEGLAB .set.

    50 subjects (25 PD / 25 CTL); PD have two sessions = medication ON/OFF.
    EEGLAB .set/.fdt @ 500 Hz, ~10 min rest with eyes open/closed blocks.
    Emits one npz per subject with meta["group"] in {PD, CTL} and
    meta["med"] in {ON, OFF, n/a} (ses-01 vs ses-02; participants.tsv
    sess1_Med / sess2_Med), so both PD-vs-CTL and (per-subject) ON/OFF
    medication-state analyses are possible.
    """
    import mne
    mne.set_log_level("ERROR")
    part = os.path.join(data_dir, "participants.tsv")
    pd_med = {}
    if os.path.exists(part):
        import csv
        for r in csv.DictReader(open(part), delimiter="\t"):
            sid = r["participant_id"][4:]
            pd_med[sid] = {"group": r.get("Group", "").strip(),
                           "s1": r.get("sess1_Med", "").strip(),
                           "s2": r.get("sess2_Med", "").strip()}
    subj_dirs = sorted(glob.glob(os.path.join(data_dir, "sub-*")))
    if limit:
        subj_dirs = subj_dirs[:limit]
    done = 0
    for sd in subj_dirs:
        sid = os.path.basename(sd)[4:]
        info = pd_med.get(sid, {})
        group = info.get("group", "")
        if group not in ("PD", "CTL"):
            continue
        label = PD_MAP.get("pd" if group == "PD" else "hc")
        sets = sorted(glob.glob(os.path.join(sd, "ses-*", "eeg",
                                             "*_task-Rest_eeg.set")))
        all_X, all_y, all_med, all_med_y = [], [], [], []
        for st in sets:
            ses = os.path.basename(os.path.dirname(os.path.dirname(st)))
            med = {"ses-01": info.get("s1"), "ses-02": info.get("s2")}.get(ses, "n/a")
            med = "OFF" if med in ("OFF", "no s2") else ("ON" if med == "ON" else "n/a")
            if group == "CTL":
                med = "n/a"
            try:
                raw = mne.io.read_raw_eeglab(st, preload=False, verbose="ERROR")
            except Exception as e:
                print(f"    {os.path.basename(st)}: read fail {e}", flush=True)
                continue
            pick_idx, have = map_to_19ch(raw, raw.ch_names)
            w = n_windows(raw)
            y = np.full(w, label, dtype=np.int64)
            win_ids, _ = cap_indices(np.arange(w), y, max_per_class)
            if len(win_ids) == 0:
                continue
            X = build_selected_windows(raw, pick_idx, win_ids,
                                       src_dtype=np.float32)
            all_X.append(zscore(X.astype(np.float32)).astype(np.float16))
            all_y.append(y[win_ids])
            med_code = 1 if med == "ON" else (0 if med == "OFF" else -1)
            all_med_y.append(np.full(len(win_ids), med_code, dtype=np.int64))
            all_med.append(med)
        if not all_X:
            print(f"  sub-{sid} ({group}): no data, skip", flush=True)
            continue
        X = np.concatenate(all_X)
        y = np.concatenate(all_y)
        y_med = np.concatenate(all_med_y)
        med = "|".join(sorted(set(all_med)))
        out = os.path.join(out_dir, f"{sid}_{out_tag}.npz")
        meta = {"dataset": "ds003490", "task": "parkinson_binary",
                "labels": PD_LABELS, "sfreq": TARGET_SFREQ,
                "n_times": WIN_LEN, "subject": f"sub-{sid}", "group": group,
                "med": med, "channels_present": int(sum(have)),
                "win_sec": WIN_LEN / TARGET_SFREQ,
                "medondo": "per-window y_med: 1=ON 0=OFF -1=n/a"}
        np.savez_compressed(out, X=X, y=y, y_med=y_med, meta=json.dumps(meta))
        print(f"  sub-{sid} ({group}, {med}): {len(X)} win -> {X.shape}",
              flush=True)
        done += 1
    return done


def process_ds003478(data_dir, out_dir, limit=None, max_per_class=None,
                     out_tag="dep"):
    """OpenNeuro ds003478 (Leenings 2021, rest-EEG depression screening).

    122 subjects, ~7.5 min eyes-open rest EEGLAB .set/.fdt @ 500 Hz, 64ch.
    Emits one npz per subject that has data. meta["group"] is
    {control, current_mdd} only for SCID-clean subjects, else "n/a" and the
    per-window y is -1 (excluded from the binary task). meta["bdi"] carries
    the BDI-II continuous severity score for all subjects (121/122 present),
    so the dimensional regression uses the full corpus.
    """
    import mne
    mne.set_log_level("ERROR")
    part = os.path.join(data_dir, "participants.tsv")
    scid, bdi = {}, {}
    if os.path.exists(part):
        import csv
        for r in csv.DictReader(open(part), delimiter="\t"):
            sid = r["participant_id"][4:]
            s = r.get("SCID", "").strip()
            scid[sid] = DEP_SCID.get(s, -1)
            b = r.get("BDI", "").strip()
            try:
                bdi[sid] = float(b)
            except ValueError:
                bdi[sid] = float("nan")
    subj_dirs = sorted(glob.glob(os.path.join(data_dir, "sub-*")))
    if limit:
        subj_dirs = subj_dirs[:limit]
    done = 0
    for sd in subj_dirs:
        sid = os.path.basename(sd)[4:]
        label = scid.get(sid, -1)
        grp = {1: "current_mdd", 0: "control"}.get(label, "n/a")
        sets = sorted(glob.glob(os.path.join(sd, "eeg", "*run-01_eeg.set")))
        all_X, all_y = [], []
        for st in sets:
            try:
                raw = mne.io.read_raw_eeglab(st, preload=False, verbose="ERROR")
            except Exception as e:
                print(f"    {os.path.basename(st)}: read fail {e}", flush=True)
                continue
            pick_idx, have = map_to_19ch(raw, raw.ch_names)
            w = n_windows(raw)
            y = np.full(w, label, dtype=np.int64)
            win_ids, _ = cap_indices(np.arange(w), y, max_per_class)
            if len(win_ids) == 0:
                continue
            X = build_selected_windows(raw, pick_idx, win_ids,
                                       src_dtype=np.float32)
            all_X.append(zscore(X.astype(np.float32)).astype(np.float16))
            all_y.append(y[win_ids])
        if not all_X:
            print(f"  sub-{sid}: no data, skip", flush=True)
            continue
        X = np.concatenate(all_X)
        y = np.concatenate(all_y)
        bdi_v = float(bdi.get(sid, float("nan")))
        out = os.path.join(out_dir, f"{sid}_{out_tag}.npz")
        meta = {"dataset": "ds003478", "task": "depression_binary",
                "labels": DEP_LABELS, "sfreq": TARGET_SFREQ,
                "n_times": WIN_LEN, "subject": f"sub-{sid}", "group": grp,
                "bdi": bdi_v,
                "channels_present": int(sum(have)),
                "win_sec": WIN_LEN / TARGET_SFREQ,
                "scid_clean": label >= 0}
        np.savez_compressed(out, X=X, y=y, meta=json.dumps(meta))
        print(f"  sub-{sid} ({grp}, BDI {meta['bdi']}): {len(X)} win -> {X.shape}",
              flush=True)
        done += 1
    return done


# ---------------------------------------------------------------------------
# UCDDB (UCD Sleep Apnea DB): apnea/hypopnea event detection from EEG (binary)
# ---------------------------------------------------------------------------
APNEA_LABELS = ["no_event", "event"]
_UCD_TYPES = {"HYP-O", "HYP-C", "HYP-M", "APNEA-O", "APNEA-C", "APNEA-M",
              "OBSTRUCTIVE APNEA", "CENTRAL APNEA", "MIXED APNEA",
              "HYPOPNEA", "APNEA"}


def _parse_ucddb_events(evt_txt):
    """Return [(onset_sec, dur_sec), ...] for respiratory events.

    respevt.txt rows: 'HH:MM:SS  TYPE  PB/CS  Duration(s)  ...'.  Only lines
    whose type token looks like a respiratory event are kept; duration is the
    first small integer token after the type (falls back to 15 s if absent).
    """
    import re
    evs = []
    t0 = None
    with open(evt_txt) as f:
        for line in f:
            m = re.match(r"\s*(\d\d):(\d\d):(\d\d)\s+(\S+)", line)
            if not m:
                continue
            hh, mm, ss, typ = m.groups()
            if typ.upper() not in _UCD_TYPES:
                continue
            onset = int(hh) * 3600 + int(mm) * 60 + int(ss)
            rest = line[m.end():].split()
            dur = 15
            for tok in rest[:3]:
                tok = tok.strip()
                if tok.isdigit():
                    v = int(tok)
                    if 5 <= v <= 120:
                        dur = v
                        break
            evs.append((onset, dur))
    return evs


def process_ucddb(data_dir, out_dir, limit=None, max_per_class=None):
    """UCDDD sleep-apnea: 30 s EEG windows labelled 'event' if they overlap a
    scored apnea/hypopnea event.  Channels C3A2/C4A1 (referential) are renamed
    to C3/C4 then spatially broadcast to the 19-ch grid.  Grouped-by-subject
    CV downstream.  meta carries clinical PSG AHI for a secondary analysis.
    """
    import mne
    mne.set_log_level("ERROR")
    # clinical AHI table
    ahi = {}
    xls = os.path.join(data_dir, "SubjectDetails.xls")
    if os.path.exists(xls):
        try:
            import pandas as pd
            df = pd.read_excel(xls)
            for _, r in df.iterrows():
                ahi[str(r["Study Number"]).strip().lower()] = float(r["PSG AHI"])
        except Exception as e:
            print(f"  AHI table read failed: {e}", flush=True)
    recs = sorted(glob.glob(os.path.join(data_dir, "*.rec")))
    if limit:
        recs = recs[:limit]
    done = 0
    for rec in recs:
        sub = os.path.basename(rec)[:-4]
        evt_txt = os.path.join(data_dir, f"{sub}_respevt.txt")
        if not os.path.exists(evt_txt):
            print(f"  {sub}: no respevt, skip", flush=True)
            continue
        evs = _parse_ucddb_events(evt_txt)
        # MNE refuses .rec; expose via a temporary .edf symlink
        link = os.path.join(data_dir, sub + ".edf")
        try:
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(os.path.abspath(rec), link)
            raw = mne.io.read_raw_edf(link, preload=False, verbose="ERROR")
        except Exception as e:
            print(f"  {sub}: read fail {e}", flush=True)
            if os.path.lexists(link):
                os.remove(link)
            continue
        # rename referential EEG -> 10-20 electrode so the montage maps it
        ren = {}
        for ch in raw.ch_names:
            cu = ch.upper()
            if cu.startswith("C3"):
                ren[ch] = "C3"
            elif cu.startswith("C4"):
                ren[ch] = "C4"
            elif cu.startswith("FP1"):
                ren[ch] = "Fp1"
            elif cu.startswith("FP2"):
                ren[ch] = "Fp2"
            elif cu.startswith("O1"):
                ren[ch] = "O1"
            elif cu.startswith("O2"):
                ren[ch] = "O2"
        if ren:
            raw.rename_channels(ren)
        pick_idx, have = map_to_19ch(raw, raw.ch_names)
        win_sec = WIN_LEN / TARGET_SFREQ
        n_win = n_windows(raw)
        if n_win == 0:
            if os.path.lexists(link):
                os.remove(link)
            continue
        y = np.zeros(n_win, dtype=np.int64)
        for onset, dur in evs:
            w_lo = int(onset // win_sec)
            w_hi = int((onset + dur) // win_sec)
            for w in range(max(0, w_lo), min(n_win - 1, w_hi) + 1):
                y[w] = 1
        keep_ids, keep_y = cap_indices(np.arange(n_win), y, max_per_class)
        X = build_selected_windows(raw, pick_idx, keep_ids,
                                   src_dtype=np.float32)
        X = zscore(X.astype(np.float32)).astype(np.float16)
        y = keep_y
        if os.path.lexists(link):
            os.remove(link)
        out = os.path.join(out_dir, f"{sub}_apnea.npz")
        meta = {"dataset": "ucddb", "task": "apnea_binary",
                "labels": APNEA_LABELS, "sfreq": TARGET_SFREQ,
                "n_times": WIN_LEN, "subject": sub,
                "ahi": ahi.get(sub, float("nan")),
                "n_events": len(evs),
                "channels_present": int(sum(have)),
                "win_sec": win_sec}
        np.savez_compressed(out, X=X, y=y, meta=json.dumps(meta))
        pos = int(y.sum())
        print(f"  {sub}: {n_win} win, {len(evs)} events -> {X.shape}, "
              f"pos={pos} ({pos/len(y):.2f}) AHI={meta['ahi']}", flush=True)
        done += 1
    return done


COGLOAD_LABELS = ["background", "arithmetic"]
COGLOAD_WIN_LEN = int(TARGET_SFREQ * 4.0)   # 4 s windows (short 60 s recordings)


def process_eegmat(data_dir, out_dir, limit=None, max_per_class=None):
    """PhysioNet eegmat (EEG during mental arithmetic): per subject two 60 s
    recordings, ``_1`` = background, ``_2`` = during mental-arithmetic task.
    Task = window-level cognitive-load binary (background vs arithmetic).
    All recordings are 21-ch 10-20 referential @500 Hz; map to 19-ch grid.
    Grouped-by-subject CV downstream.  meta carries group label per window.
    """
    import mne
    mne.set_log_level("ERROR")
    edfs = sorted(glob.glob(os.path.join(data_dir, "Subject*_*.edf")))
    if limit:
        subs = sorted({os.path.basename(e).split("_")[0] for e in edfs})[:limit]
        edfs = [e for e in edfs if os.path.basename(e).split("_")[0] in subs]
    done = 0
    for edf in edfs:
        base = os.path.basename(edf)[:-4]          # e.g. Subject00_1
        sub, phase = base.rsplit("_", 1)
        is_task = int(phase == "2")
        try:
            raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
        except Exception as e:
            print(f"  {base}: read fail {e}", flush=True)
            continue
        pick_idx, have = map_to_19ch(raw, raw.ch_names)
        n_win = n_windows(raw, win_len=COGLOAD_WIN_LEN)
        if n_win == 0:
            continue
        ids = np.arange(n_win)
        X = build_selected_windows(raw, pick_idx, ids, win_len=COGLOAD_WIN_LEN,
                                   src_dtype=np.float32)
        X = zscore(X.astype(np.float32)).astype(np.float16)
        y = np.full(n_win, is_task, dtype=np.int64)
        out = os.path.join(out_dir, f"{base}_cogload.npz")
        meta = {"dataset": "eegmat", "task": "cogload_binary",
                "labels": COGLOAD_LABELS, "sfreq": TARGET_SFREQ,
                "n_times": COGLOAD_WIN_LEN, "subject": sub, "phase": phase,
                "channels_present": int(sum(have)), "win_sec": 4.0}
        np.savez_compressed(out, X=X, y=y, meta=json.dumps(meta))
        print(f"  {base}: {n_win} win, phase={'task' if is_task else 'bg'}",
              flush=True)
        done += 1
    return done


DATASETS = {
    "ucddb": process_ucddb,
    "eegmat": process_eegmat,
    "sleep_edf": process_sleep_edf,
    "chbmit": process_chbmit,
    "ds004504": process_ds004504,
    "siena": process_siena,
    "ds002778": process_ds002778,
    "ds003490": process_ds003490,
    "ds003478": process_ds003478,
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
    ap.add_argument("--out-tag", default=None,
                    help="output suffix for ds003490 (default parkinson490)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mpc = args.max_per_class or None
    if args.dataset == "ds003490" and args.out_tag:
        n = process_ds003490(args.data_dir, args.out_dir, args.limit, mpc,
                             out_tag=args.out_tag)
    else:
        n = DATASETS[args.dataset](args.data_dir, args.out_dir, args.limit, mpc)
    print(f"\nDONE: {n} {args.dataset} records -> {args.out_dir}")


if __name__ == "__main__":
    main()
