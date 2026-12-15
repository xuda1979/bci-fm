#!/usr/bin/env python3
"""Download missing CHB-MIT EDFs (chb06-23) from PhysioNet, skipping existing files.
   Scrapes the per-subject PhysioNet index page, then fetches from S3 mirror with
   per-file sanity (content-length / heuristic size floor). Resume-safe."""
import os, re, sys, glob, shutil
import concurrent.futures as cf
import urllib.request, urllib.error, time, random

RAW = "/Users/daxu/software/bci-fm/data/raw/chbmit"
PAGE = "https://physionet.org/files/chbmit/1.0.0/{subj}/"
S3 = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0/{subj}/{fname}"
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
        return (subj, fname, "have")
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
                return (subj, fname, f"toosmall:{s}")
            os.replace(tmp, dst)
            return (subj, fname, f"ok:{s >> 20}MB")
        except Exception as e:
            if attempt == 2:
                if os.path.exists(tmp):
                    os.remove(tmp)
                return (subj, fname, f"fail:{type(e).__name__}")
            time.sleep(3 + attempt * 3)
    return (subj, fname, "fail")

def main():
    import shutil
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="",
                    help="comma-separated subject list to download (default: all missing)")
    args = ap.parse_args()
    only = {s.strip() for s in args.subjects.split(",") if s.strip()}
    subs = sorted(s for s in os.listdir(RAW) if re.fullmatch(r"chb\d{2}", s))
    # subjects with complete EDF sets already downloaded
    compl = {s for s in subs if glob.glob(os.path.join(RAW, s, "*.edf"))}
    todo = [s for s in subs if s not in compl]
    if only:
        todo = [s for s in todo if s in only]
    if not todo:
        print("no subjects need EDFs")
        return
    tasks = []
    for s in todo:
        try:
            fs = list_edfs(s)
        except Exception as e:
            print(f"{s}: list fail {e}", flush=True)
            continue
        for f in fs:
            tasks.append((s, f))
    random.shuffle(tasks)
    print(f"{len(todo)} subjects, {len(tasks)} EDF files", flush=True)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(fetch_one, tasks):
            done += 1
            print(f"[{done}/{len(tasks)}] {res[0]}/{res[1]}: {res[2]}", flush=True)
    print("DONE")

if __name__ == "__main__":
    main()
