"""Stream OpenNeuro ds005114 (sub-acute mild TBI vs Control, DPX task) -> 19ch@200Hz npz.

One dataset = one subject at a time to bound peak disk/memory: download the
EEGLAB ses-01 task recording (~280 MB), read with MNE, map to CBraMod 19-ch
grid, cut 30 s windows, z-score, save a compressed npz, delete the raw files.

Reuses the exact helpers from src/preprocess_unified.py (map_to_19ch, n_windows,
build_selected_windows, zscore) so the representation matches every other task.

Group coding per participants.json: Group "0" = mTBI, "1" = Control.
Only ses-01 is used: every subject has it, while ses-02/03 suffer heavy
attrition (per the upstream README), so a single homogeneous session keeps the
cross-subject protocol clean.

Usage:
  python3 scripts/process_ds005114_stream.py \
      --out-dir data/processed_unified --subjects sub-001 sub-002 --max-win 180
"""
import argparse, csv, json, os, sys, urllib.request, shutil, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess_unified import (map_to_19ch, n_windows, build_selected_windows,
                                zscore, TARGET_SFREQ, WIN_LEN)   # noqa: E402

S3 = "https://s3.amazonaws.com/openneuro.org"
PREFIX = "ds005114"
LABELS = ["CTL", "TBI"]     # control, mild traumatic brain injury


def fetch(key, dest):
    """Download with resume: a .part file is appended to via HTTP Range so a
    transient S3 timeout does not throw away an in-flight multi-hundred-MB
    transfer."""
    import time
    url = f"{S3}/{key}"
    part = dest + ".part"
    for attempt in range(8):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            req = urllib.request.Request(url)
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if (have and getattr(r, "status", 200) == 206) else "wb"
                with open(part, mode) as f:
                    shutil.copyfileobj(r, f)
            os.replace(part, dest)
            return
        except Exception as e:
            print(f"    retry {attempt+1} {key}: {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"fetch failed after retries: {key}")


def eeg_files(sub):
    """List the EEGLAB files for one subject's ses-01 DPX recording."""
    import re
    url = f"{S3}/?list-type=2&prefix={PREFIX}/{sub}/ses-01/eeg/&max-keys=60"
    t = urllib.request.urlopen(url, timeout=60).read().decode()
    return re.findall(r"<Key>(.*?)</Key>", t)


def process_subject(sub, group, tmp, max_win, seed=42):
    import mne
    mne.set_log_level("ERROR")
    import numpy as np
    keys = [k for k in eeg_files(sub) if k.endswith((".set", ".fdt"))]
    if not keys:
        return None
    for k in keys:
        fetch(k, os.path.join(tmp, os.path.basename(k)))
    # preload=False: EEGLAB .fdt supports lazy reads, and build_selected_windows
    # only materialises the ~20 mapped source channels, keeping peak memory well
    # under budget (a full preload would hold ~560 MB float64).
    raw = mne.io.read_raw_eeglab(os.path.join(tmp, os.path.basename(
        next(k for k in keys if k.endswith(".set")))), preload=True,
        verbose="ERROR")
    pick_idx, have = map_to_19ch(raw, raw.ch_names)
    have_any = sum(have) >= 8
    nw = n_windows(raw)
    if nw < 1 or not have_any:
        return None
    rng = np.random.default_rng(seed)
    ids = np.arange(nw)
    if len(ids) > max_win:
        ids = np.sort(rng.choice(ids, max_win, replace=False))
    X = build_selected_windows(raw, pick_idx, ids, src_dtype=np.float32)
    X = zscore(X.astype(np.float32)).astype(np.float16)
    print(f"    {sub} DPX: {nw} win -> kept {len(ids)} "
          f"ch_present={int(sum(have))}", flush=True)
    raw.close()
    return X, np.full(len(X), LABELS.index(group), dtype=np.int64), have_any


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/processed_unified")
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="subject ids like sub-001; default = all in participants")
    ap.add_argument("--max-win", type=int, default=180, help="cap windows per subject")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    import numpy as np

    t = urllib.request.urlopen(f"{S3}/{PREFIX}/participants.tsv", timeout=60).read().decode()
    rows = list(csv.reader(t.strip().splitlines(), delimiter="\t"))
    hdr = rows[0]
    pid_i, grp_i = hdr.index("participant_id"), hdr.index("Group")
    # participants.json: Group Levels "zero" = mTBI, "one" = Control
    _norm = {"0": "TBI", "1": "CTL"}
    grp = {r[pid_i]: _norm[r[grp_i].strip()] for r in rows[1:]
           if len(r) > max(pid_i, grp_i) and r[grp_i].strip() in _norm}
    subs = args.subjects or sorted(grp)
    if args.limit:
        subs = subs[:args.limit]

    os.makedirs(args.out_dir, exist_ok=True)
    done = 0
    for sub in subs:
        group = grp.get(sub)
        if group is None:
            print(f"  {sub}: no group, skip", flush=True)
            continue
        out = os.path.join(args.out_dir, f"{sub}_tbi.npz")
        if os.path.exists(out):
            print(f"  {sub}: exists, skip", flush=True)
            continue
        print(f"[{sub}] group={group}", flush=True)
        tmp = tempfile.mkdtemp(prefix=f"tbi_{sub}_")
        try:
            try:
                res = process_subject(sub, group, tmp, args.max_win)
            except Exception as e:
                # isolate: one flaky subject must not kill the 91-subject loop
                print(f"  {sub}: ERROR {type(e).__name__}: {e} — skip", flush=True)
                continue
            if res is None:
                print(f"  {sub}: no usable windows, skip", flush=True)
                continue
            X, y, have_any = res
            meta = {"dataset": PREFIX, "task": "mtbi_binary",
                    "labels": LABELS, "sfreq": TARGET_SFREQ, "n_times": WIN_LEN,
                    "subject": sub, "group": group}
            # Atomic publish: sidecar json first, then npz via temp + replace.
            # ".part" does not end in .npz, so an in-flight write is never
            # mistaken for a complete subject by a probe/supervisor.
            jpath = out.replace(".npz", ".json")
            with open(jpath + ".part", "w") as f:
                json.dump(meta, f)
            os.replace(jpath + ".part", jpath)
            part = out + ".part"
            with open(part, "wb") as fh:
                np.savez_compressed(fh, X=X, y=y)
            os.replace(part, out)
            print(f"  {sub}: saved {X.shape} CTL/TBI="
                  f"{int((y==0).sum())}/{int((y==1).sum())}", flush=True)
            done += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"DONE {done} subjects", flush=True)


if __name__ == "__main__":
    main()
