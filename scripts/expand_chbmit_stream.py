#!/usr/bin/env python3
"""Expand the CHB-MIT seizure corpus from 12 to all 24 subjects (paper
limitation 1).

Streams one subject at a time to bound peak disk (only ~12 GiB free): download
that subject's EDFs from the PhysioNet S3 mirror, preprocess them to
{subj}_seizure.npz via the exact preprocess_unified.process_chbmit pipeline
(same 19ch@200Hz mapping, 4 s windows, per-file max_per_class cap, z-score),
verify the npz, then delete the raw files. Idempotent: subjects whose npz
already exists are skipped, so a crash costs only the in-flight subject.

Usage:
  python3 scripts/expand_chbmit_stream.py [--max-per-class 200]
"""
import argparse
import concurrent.futures as cf
import glob
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess_unified import process_chbmit  # noqa: E402

RAW = "data/raw/chbmit"
OUT = "data/processed_unified"
PAGE = "https://physionet.org/files/chbmit/1.0.0/{subj}/"
S3 = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0/{subj}/{fname}"
ALL_SUBS = [f"chb{i:02d}" for i in range(1, 25)]
MIN_SIZE_B = 300_000          # chb EDFs are >= ~1MB
MIN_SIZE_RM = 500_000         # if existing file < this, re-fetch (partial)


def list_edfs(subj):
    req = urllib.request.Request(PAGE.format(subj=subj),
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode("utf-8", "ignore")
    files = sorted(set(re.findall(r'href="(' + re.escape(subj) + r'_\d+\.edf)"', html)))
    if not files:
        raise RuntimeError(f"no EDF hrefs parsed for {subj}")
    return files


def fetch_one(args):
    subj, fname = args
    d = os.path.join(RAW, subj)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, fname)
    if os.path.exists(dst) and os.path.getsize(dst) >= MIN_SIZE_RM:
        return f"have"
    tmp = dst + ".part"
    url = S3.format(subj=subj, fname=fname)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            s = os.path.getsize(tmp)
            if s < MIN_SIZE_B:
                os.remove(tmp)
                return f"toosmall:{s}"
            os.replace(tmp, dst)
            return f"ok:{s >> 20}MB"
        except Exception as e:
            if attempt == 2:
                if os.path.exists(tmp):
                    os.remove(tmp)
                return f"fail:{type(e).__name__}"
            time.sleep(3 + attempt * 3)
    return "fail"


def fetch_summary(subj):
    """Fetch the seizure-annotation summary (without it, events parse empty
    and the subject would be saved as all-background)."""
    dst = os.path.join(RAW, subj, f"{subj}-summary.txt")
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        return "have"
    url = S3.format(subj=subj, fname=f"{subj}-summary.txt")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
            return f"ok:{os.path.getsize(dst)}"
        except Exception as e:
            if attempt == 2:
                return f"fail:{type(e).__name__}"
            time.sleep(3)
    return "fail"


def process_one(subj, max_per_class):
    """Preprocess a downloaded subject via the canonical pipeline and verify."""
    npz = os.path.join(OUT, f"{subj}_seizure.npz")
    if os.path.exists(npz):
        return True
    tmp = tempfile.mkdtemp(prefix=f"chbexp_{subj}_")
    try:
        # process_chbmit globs data_dir/chb*; expose only this subject
        os.symlink(os.path.abspath(os.path.join(RAW, subj)),
                   os.path.join(tmp, subj))
        process_chbmit(tmp, OUT, max_per_class=max_per_class)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return os.path.exists(npz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=200,
                    help="per-file background cap (200 matches the original "
                         "12-subj run: e.g. chb24 bg=4800 = 24 files x 200)")
    ap.add_argument("--subjects", nargs="*", default=None)
    args = ap.parse_args()

    os.makedirs(RAW, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    todo = args.subjects or [s for s in ALL_SUBS
                             if not os.path.exists(os.path.join(OUT, f"{s}_seizure.npz"))]
    print(f"CHBEXP todo ({len(todo)}): {' '.join(todo)}", flush=True)

    for subj in todo:
        npz = os.path.join(OUT, f"{subj}_seizure.npz")
        if os.path.exists(npz):
            print(f"[{subj}] npz exists, skip", flush=True)
            continue
        print(f"[{subj}] downloading", flush=True)
        try:
            files = list_edfs(subj)
        except Exception as e:
            print(f"  {subj}: list fail {type(e).__name__}: {e} — skip", flush=True)
            continue
        tasks = [(subj, f) for f in files]
        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            for i, res in enumerate(ex.map(fetch_one, tasks)):
                print(f"  {subj} dl [{i+1}/{len(tasks)}] {os.path.basename(tasks[i][1])}: "
                      f"{res}", flush=True)
        sres = fetch_summary(subj)
        print(f"  {subj} summary: {sres}", flush=True)
        have = len(glob.glob(os.path.join(RAW, subj, "*.edf")))
        if have < len(tasks) * 0.5:
            print(f"  {subj}: only {have}/{len(tasks)} EDFs downloaded — skip", flush=True)
            continue
        print(f"[{subj}] preprocessing ({have} EDFs)", flush=True)
        try:
            ok = process_one(subj, args.max_per_class)
        except Exception as e:
            print(f"  {subj}: preprocess ERROR {type(e).__name__}: {e}", flush=True)
            ok = False
        if ok:
            # npz is the durable artifact; raw files only cost disk
            shutil.rmtree(os.path.join(RAW, subj), ignore_errors=True)
            print(f"[{subj}] OK npz saved, raw deleted", flush=True)
        else:
            print(f"[{subj}] FAILED — raw kept for retry", flush=True)
    n_done = sum(1 for s in ALL_SUBS
                 if os.path.exists(os.path.join(OUT, f"{s}_seizure.npz")))
    print(f"CHBEXP COMPLETE chb_npz={n_done}/24", flush=True)


if __name__ == "__main__":
    main()
