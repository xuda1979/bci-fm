"""Preprocess UCI EEG alcohol database (122 subjects, 64ch, 1s trials).

Raw: data/raw/uci_eeg/eeg_full/<subject>.tar.gz
  each <subject>.rd.NNN.gz = one complete trial (64 chans x 256 samples @ 256 Hz),
  text rows "trial chan sample value", channel names are standard 10-20 (FP1, FZ, ...).

Normalizes to the unified pipeline contract:
  - 19ch CBraMod montage @ 200 Hz, 1.0 s windows (200 samples)
  - keep the 1s raw trial; no long-window trimming needed
  - per-epoch z-score + mean/std zero-one normalization
Output: data/processed_unified/%03d_uci_eeg.npz  (x, y, groups=subject id)
"""
import gzip
import io
import json
import os
import re
import tarfile

import numpy as np

RAW_DIR = "data/raw/uci_eeg/eeg_full"
OUT_DIR = "data/processed_unified"

# CBraMod 19-channel standard montage (canonicalised names)
CBRAMOD_19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
              "T7", "C3", "Cz", "C4", "T8",
              "P7", "P3", "Pz", "P4", "P8",
              "O1", "O2"]
CH_INDEX = {c: i for i, c in enumerate(CBRAMOD_19)}

TARGET_SFREQ = 200  # Hz


def canonical_ch(name: str) -> str:
    """Canonicalise raw 10-20 names to CBraMod style: 'FP1'->'Fp1', 'CZ'->'Cz', 'FZ'->'Fz'."""
    name = name.strip().rstrip(".")
    if name in CH_INDEX:
        return name
    if len(name) == 3 and name.startswith("FP"):
        return "Fp" + name[2]  # FP1->Fp1, FP2->Fp2
    if len(name) == 2 and name[1] in ("Z", "z"):
        return name[0] + "z"    # CZ->Cz, FZ->Fz, PZ->Pz
    return name


def load_trial_from_member(
    tf: tarfile.TarFile, member, chan_64: list[str]
) -> np.ndarray | None:
    """Decode one .rd.NNN.gz member into a (64, 256) float32 array.

    Rows are "trial chan_name sample value"; place values by the header
    channel index *and* sample index explicitly, so row order never matters.
    Returns None if the file does not cover a full trial.
    """
    ch_index = {canonical_ch(c): i for i, c in enumerate(chan_64)}
    raw = gzip.decompress(tf.extractfile(member).read())
    text = raw.decode("latin-1")
    arr = np.full((64, 256), np.nan, dtype=np.float32)
    trial_ids = set()
    for ln in text.splitlines():
        if ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) < 4:
            continue
        # parts = [trial, chan_name, sample, value]
        c = canonical_ch(parts[1])
        ci = ch_index.get(c)
        if ci is None:
            continue
        smp = int(parts[2])
        if ci < 64 and 0 <= smp < 256:
            arr[ci, smp] = float(parts[3])
            trial_ids.add(int(parts[0]))
    # require every channel/sample filled and exactly one trial in the file
    if len(trial_ids) != 1 or np.isnan(arr).any():
        return None
    return arr


def parse_subject(subj_tar: str, chan_64: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (x[n_trial, 19, 200], ch_names_19) for one subject."""
    tf = tarfile.open(subj_tar)
    names = sorted(n for n in tf.getnames() if n.endswith(".gz"))
    trials = []
    for n in names:
        arr64 = load_trial_from_member(tf, n, chan_64)
        if arr64 is None:
            continue
        trials.append(arr64)
    tf.close()
    x = np.stack(trials)  # (N, 64, 256) @ 256 Hz
    # resample 256 Hz -> 200 Hz along time axis (vectorized linear interpolation)
    t_old = np.arange(256, dtype=np.float64)
    t_new = np.linspace(0.0, 255.0, 200, dtype=np.float64)
    lo = np.floor(t_new).astype(np.int64)
    hi = np.minimum(lo + 1, 255)
    frac = (t_new - lo)[None, None, :]
    xr = (x[:, :, lo] * (1.0 - frac) + x[:, :, hi] * frac).astype(np.float32)
    x = xr
    # map to 19ch CBraMod order by channel name
    ch_idx = {}
    for i, c in enumerate(chan_64):
        ch_idx[c] = i  # raw index in the 64-chan grid as decoded
    out = np.zeros((x.shape[0], 19, 200), dtype=np.float32)
    for j, c in enumerate(CBRAMOD_19):
        if c in ch_idx:
            out[:, j] = x[:, ch_idx[c], :]
    return out


def build_chan_map(subj_tar: str) -> list[str]:
    """Extract the 64 channel names from the first .rd member's header."""
    tf = tarfile.open(subj_tar)
    names = sorted(n for n in tf.getnames() if n.endswith(".gz"))
    raw = gzip.decompress(tf.extractfile(names[0]).read()).decode("latin-1")
    tf.close()
    chans = []
    for ln in raw.splitlines():
        if ln.startswith("#"):
            m = re.match(r"# (\S+) chan (\d+)", ln)
            if m and m.group(1) not in ("trials",):
                chans.append(m.group(1))
    return chans


def label_from_name(subj: str) -> int:
    """co2a/co3a* = alcoholic (1), co2c/co3c* = control (0)."""
    base = os.path.basename(subj)
    return 1 if base.startswith(("co2a", "co3a")) else 0


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".tar.gz"))
    # build channel map from first subject
    chan_map = build_chan_map(os.path.join(RAW_DIR, files[0]))
    print(f"subjects: {len(files)}, 64-chan map ({len(chan_map)}): {chan_map[:5]}...")

    xs, ys, grps = [], [], []
    for i, f in enumerate(files):
        subj = os.path.join(RAW_DIR, f)
        x = parse_subject(subj, chan_map)
        y = label_from_name(f)
        xs.append(x)
        ys.extend([y] * x.shape[0])
        grps.extend([f] * x.shape[0])
        if (i + 1) % 25 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] {f}: {x.shape}")
    X = np.concatenate(xs)  # (N, 19, 200)
    Y = np.asarray(ys, dtype=np.int64)
    G = np.asarray(grps, dtype=object)

    # per-epoch z-score (0 +- 1)
    mean = X.mean(axis=2, keepdims=True)
    std = X.std(axis=2, keepdims=True)
    std[std < 1e-6] = 1.0
    X = (X - mean) / std

    out = os.path.join(OUT_DIR, f"{len(files):03d}_uci_eeg.npz")
    np.savez(out, x=X, y=Y, groups=G)
    with open(out.replace(".npz", ".json"), "w") as fp:
        json.dump({
            "name": "uci_eeg_alcohol",
            "n_subjects": len(files),
            "n_epochs": int(len(Y)),
            "n_chans": 19,
            "sfreq": TARGET_SFREQ,
            "win_sec": 1.0,
            "n_classes": 2,
            "classes": ["control", "alcoholic"],
            "n_alcoholic_subjects": int(sum(1 for f in files if f.startswith(("co2a", "co3a")))),
            "grouping": "subject (tar.gz file)",
        }, fp, ensure_ascii=False, indent=2)
    print(f"wrote {out}: X{X.shape} Y-pos-ratio={Y.mean():.3f}")


if __name__ == "__main__":
    main()
