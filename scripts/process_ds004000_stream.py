"""Stream OpenNeuro ds004000 (Schizophrenia vs Healthy Control) -> 19ch@200Hz npz.

One dataset = one subject at a time to bound peak disk/memory: download the
two BrainVision task runs, read with MNE, map to CBraMod 19-ch grid, cut 30 s
windows, z-score, save a compressed npz, delete the raw files.

Reuses the exact helpers from src/preprocess_unified.py (map_to_19ch, n_windows,
build_selected_windows, zscore) so the representation matches every other task.

Usage:
  python3 scripts/process_ds004000_stream.py \
      --out-dir data/processed_unified --subjects sub-000 sub-001 --max-win 180
"""
import argparse, json, os, sys, urllib.request, shutil, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess_unified import (map_to_19ch, n_windows, build_selected_windows,
                                zscore, TARGET_SFREQ, WIN_LEN)   # noqa: E402

S3 = "https://s3.amazonaws.com/openneuro.org"
TASKS = ["proposer", "responder"]          # two runs per subject
LABELS = ["HC", "SZ"]                       # healthy control, schizophrenia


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


def run_files(sub):
    """List the BrainVision files for one subject's two task runs."""
    import re
    url = f"{S3}/?list-type=2&prefix=ds004000/{sub}/&max-keys=60"
    t = urllib.request.urlopen(url, timeout=60).read().decode()
    return re.findall(r"<Key>(.*?)</Key>", t)


def process_subject(sub, group, tmp, max_win, seed=42):
    import mne
    mne.set_log_level("ERROR")
    import numpy as np
    keys = [k for k in run_files(sub) if k.endswith((".eeg", ".vhdr", ".vmrk", ".json"))]
    # group by task, keep only task runs
    per_task_X = []
    have_any = False
    for task in TASKS:
        tkeys = [k for k in keys if f"task-{task}_" in k]
        vhdr = [k for k in tkeys if k.endswith(".vhdr")]
        if not vhdr:
            continue
        for k in tkeys:
            fetch(k, os.path.join(tmp, os.path.basename(k)))
        # Some upstream .vhdr files reference a stale internal DataFile/
        # MarkerFile name (e.g. sub-042 declares DataFile=019_P1.dat while the
        # uploaded data file is sub-042_task-proposer_run-1_eeg.eeg).  Rewrite
        # those two header lines to the basenames actually on disk so MNE can
        # resolve them; otherwise read_raw_brainvision raises FileNotFoundError
        # and the whole subject is dropped.
        vhdr_path = os.path.join(tmp, os.path.basename(vhdr[0]))
        tmpl = f"task-{task}_"
        eeg_name = next((os.path.basename(k) for k in tkeys if k.endswith(".eeg")
                         and tmpl in k), None)
        vmrk_name = next((os.path.basename(k) for k in tkeys if k.endswith(".vmrk")
                          and tmpl in k), None)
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
        raw = mne.io.read_raw_brainvision(vhdr_path,
                                          preload=True, verbose="ERROR")
        pick_idx, have = map_to_19ch(raw, raw.ch_names)
        have_any = have_any or (sum(have) >= 8)
        nw = n_windows(raw)
        if nw < 1:
            raw.close(); continue
        # cap windows per task to bound npz size
        rng = np.random.default_rng(seed)
        ids = np.arange(nw)
        if len(ids) > max_win:
            ids = np.sort(rng.choice(ids, max_win, replace=False))
        X = build_selected_windows(raw, pick_idx, ids)      # float16 [k,19,6000]
        X = zscore(X.astype(np.float32)).astype(np.float16)
        per_task_X.append(X)
        print(f"    {sub} {task}: {nw} win -> kept {len(ids)} ch_present={int(sum(have))}",
              flush=True)
        raw.close()
        # clear raw files for this task before next
        for f in os.listdir(tmp):
            try: os.remove(os.path.join(tmp, f))
            except OSError: pass
    if not per_task_X:
        return None
    X = np.concatenate(per_task_X, axis=0)
    y = np.full(len(X), LABELS.index(group), dtype=np.int64)
    return X, y, have_any


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/processed_unified")
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="subject ids like sub-000; default = all in participants")
    ap.add_argument("--max-win", type=int, default=180, help="cap windows per task")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    import numpy as np

    # participants -> group
    t = urllib.request.urlopen(f"{S3}/ds004000/participants.tsv", timeout=60).read().decode()
    rows = [ln.split("\t") for ln in t.strip().splitlines()[1:]]
    # ds004000 participants.tsv uses group HC / P (patient). Normalize P -> SZ
    # so LABELS.index() resolves; otherwise every patient raises ValueError and
    # is silently skipped, leaving a degenerate all-HC task.
    _norm = {"HC": "HC", "P": "SZ", "SZ": "SZ"}
    grp = {r[0]: _norm.get(r[1].strip(), r[1].strip())
           for r in rows if len(r) >= 2}
    subs = args.subjects or sorted(grp)
    if args.limit:
        subs = subs[:args.limit]

    os.makedirs(args.out_dir, exist_ok=True)
    done = 0
    for sub in subs:
        group = grp.get(sub, "HC")
        out = os.path.join(args.out_dir, f"{sub}_sz.npz")
        if os.path.exists(out):
            print(f"  {sub}: exists, skip", flush=True); continue
        print(f"[{sub}] group={group}", flush=True)
        tmp = tempfile.mkdtemp(prefix=f"sz_{sub}_")
        try:
            try:
                res = process_subject(sub, group, tmp, args.max_win)
            except Exception as e:
                # isolate: one flaky subject must not kill the 43-subject loop
                print(f"  {sub}: ERROR {type(e).__name__}: {e} — skip", flush=True)
                continue
            if res is None:
                print(f"  {sub}: no windows, skip", flush=True); continue
            X, y, have_any = res
            if not have_any:
                print(f"  {sub}: <8 ch present, skip", flush=True); continue
            meta = {"dataset": "ds004000", "task": "schizophrenia_binary",
                    "labels": LABELS, "sfreq": TARGET_SFREQ, "n_times": WIN_LEN,
                    "subject": sub, "group": group}
            # Atomic publish: write the sidecar json first, then the npz via a
            # temp file + os.replace.  The supervisor counts *_sz.npz to detect
            # a full pass and may launch the probe the moment the count hits 43;
            # without this an in-flight np.savez_compressed would appear as a
            # complete file and the probe could load a truncated archive.
            # ".part" does not end in .npz, so it is never counted.
            jpath = out.replace(".npz", ".json")
            with open(jpath + ".part", "w") as f:
                json.dump(meta, f)
            os.replace(jpath + ".part", jpath)
            part = out + ".part"
            with open(part, "wb") as fh:
                np.savez_compressed(fh, X=X, y=y)
            os.replace(part, out)
            print(f"  {sub}: saved {X.shape} HC/SZ={int((y==0).sum())}/{int((y==1).sum())}",
                  flush=True)
            done += 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"DONE {done} subjects", flush=True)


if __name__ == "__main__":
    main()
