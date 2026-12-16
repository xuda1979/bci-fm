"""Stream OpenNeuro ds008875 (resting EEG, Parkinson's disease vs Control) ->
19ch@200Hz npz.

Third independent PD corpus (after ds002778 and ds003490), by far the largest:
156 PD + 78 Control (+18 DBS, excluded from the binary task).  BrainVision
task-rest, ~35 MB/subject, 500 Hz, 63-channel standard 10-05 montage mapped
onto CBraMod's 19-ch grid via the shared helper (all 19 targets covered).

One subject at a time to bound peak disk/memory: download the four eeg/ files,
read with MNE, map, cut 30 s windows, z-score, save a compressed npz, delete
the raw files.  Reuses the exact helpers from src/preprocess_unified.py so the
representation matches every other task.  Modelled on the proven
process_ds004000_stream.py, including the stale-.vhdr defensive rewrite.

Usage:
  python3 scripts/process_ds008875_stream.py \
      --out-dir data/processed_unified --subjects sub-Control1001 --max-win 180
"""
import argparse, csv, json, os, sys, urllib.request, shutil, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess_unified import (map_to_19ch, n_windows, build_selected_windows,
                                zscore, TARGET_SFREQ, WIN_LEN)   # noqa: E402

S3 = "https://s3.amazonaws.com/openneuro.org"
PREFIX = "ds008875"
LABELS = ["CTL", "PD"]       # control, Parkinson's disease
# participants.tsv group values -> label; DBS (deep-brain-stimulation patients,
# a different surgical population) is intentionally excluded from the binary task
_norm = {"Control": "CTL", "PD": "PD"}


def fetch(key, dest):
    """Download with resume: a .part file is appended to via HTTP Range so a
    transient S3 timeout does not throw away an in-flight transfer."""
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
    """List the BrainVision files for one subject's task-rest recording.

    Retry with backoff: under a sustained burst the S3 listing endpoint gets
    rate-limited/connection-reset far more often than a single request (the
    sub-CT001..CT004 first pass all dropped with URLError before this retry
    existed), and unlike fetch() there is no .part file to resume a listing
    from — so the retry IS the resume."""
    import re, time
    url = f"{S3}/?list-type=2&prefix={PREFIX}/{sub}/eeg/&max-keys=60"
    for attempt in range(8):
        try:
            t = urllib.request.urlopen(url, timeout=60).read().decode()
            return re.findall(r"<Key>(.*?)</Key>", t)
        except Exception as e:
            print(f"    retry {attempt+1} listing {sub}: {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"listing failed after retries: {sub}")


def process_subject(sub, group, tmp, max_win, seed=42):
    import mne
    mne.set_log_level("ERROR")
    import numpy as np
    keys = eeg_files(sub)
    vhdr = [k for k in keys if k.endswith(".vhdr")]
    if not vhdr:
        return None
    for k in keys:
        if k.endswith((".eeg", ".vhdr", ".vmrk")):
            fetch(k, os.path.join(tmp, os.path.basename(k)))
    # Defensive: some upstream .vhdr files may reference stale internal
    # DataFile/MarkerFile names; rewrite them to the basenames on disk.
    vhdr_path = os.path.join(tmp, os.path.basename(vhdr[0]))
    eeg_name = next((os.path.basename(k) for k in keys if k.endswith(".eeg")), None)
    vmrk_name = next((os.path.basename(k) for k in keys if k.endswith(".vmrk")), None)
    if eeg_name:
        with open(vhdr_path, "r", errors="replace") as f:
            lines = f.readlines()
        for i, ln in enumerate(lines):
            if ln.startswith("DataFile="):
                lines[i] = f"DataFile={eeg_name}\n"
            elif ln.startswith("MarkerFile=") and vmrk_name:
                lines[i] = f"MarkerFile={vmrk_name}\n"
        with open(vhdr_path, "w") as f:
            f.writelines(lines)
    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose="ERROR")
    pick_idx, have = map_to_19ch(raw, raw.ch_names)
    have_any = sum(have) >= 8
    nw = n_windows(raw)
    if nw < 1 or not have_any:
        return None
    rng = np.random.default_rng(seed)
    ids = np.arange(nw)
    if len(ids) > max_win:
        ids = np.sort(rng.choice(ids, max_win, replace=False))
    X = build_selected_windows(raw, pick_idx, ids)      # float16 [k,19,6000]
    X = zscore(X.astype(np.float32)).astype(np.float16)
    print(f"    {sub} rest: {nw} win -> kept {len(ids)} ch_present={int(sum(have))}",
          flush=True)
    raw.close()
    return X, np.full(len(X), LABELS.index(group), dtype=np.int64), have_any


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/processed_unified")
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="subject ids like sub-Control1001; default = all Control+PD")
    ap.add_argument("--max-win", type=int, default=180, help="cap windows per subject")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    import numpy as np

    t = urllib.request.urlopen(f"{S3}/{PREFIX}/participants.tsv", timeout=60).read().decode()
    rows = list(csv.reader(t.strip().splitlines(), delimiter="\t"))
    hdr = rows[0]
    pid_i, grp_i = hdr.index("participant_id"), hdr.index("group")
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
            print(f"  {sub}: no usable group, skip", flush=True)
            continue
        out = os.path.join(args.out_dir, f"{sub}_parkinson875.npz")
        if os.path.exists(out):
            print(f"  {sub}: exists, skip", flush=True)
            continue
        print(f"[{sub}] group={group}", flush=True)
        tmp = tempfile.mkdtemp(prefix=f"pd875_{sub}_")
        try:
            try:
                res = process_subject(sub, group, tmp, args.max_win)
            except Exception as e:
                # isolate: one flaky subject must not kill the 234-subject loop
                print(f"  {sub}: ERROR {type(e).__name__}: {e} — skip", flush=True)
                continue
            if res is None:
                print(f"  {sub}: no usable windows, skip", flush=True)
                continue
            X, y, have_any = res
            meta = {"dataset": PREFIX, "task": "parkinson875_binary",
                    "labels": LABELS, "sfreq": TARGET_SFREQ, "n_times": WIN_LEN,
                    "subject": sub, "group": group}
            # Atomic publish: sidecar json first, then npz via temp + replace,
            # so a supervisor/probe never sees a truncated archive.
            jpath = out.replace(".npz", ".json")
            with open(jpath + ".part", "w") as f:
                json.dump(meta, f)
            os.replace(jpath + ".part", jpath)
            part = out + ".part"
            with open(part, "wb") as fh:
                # meta goes INSIDE the npz too: probe_parkinson.py materialises
                # .X.npy/.y.npy from the npz and re-derives the sidecar from
                # d["meta"]; a sidecar-only meta would KeyError at probe time.
                np.savez_compressed(fh, X=X, y=y, meta=json.dumps(meta))
            os.replace(part, out)
            print(f"  {sub}: saved {X.shape} CTL/PD="
                  f"{int((y==0).sum())}/{int((y==1).sum())}", flush=True)
            done += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"DONE {done} subjects", flush=True)


if __name__ == "__main__":
    main()
