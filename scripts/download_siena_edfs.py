#!/usr/bin/env python3
"""Download Siena Scalp EEG (PhysioNet, siena-scalp-eeg/1.0.0) EDFs + seizure lists.

Siena = focal-epilepsy long-term recordings, 29-ch (PN10 20-ch) @ 512 Hz.
Files are large (70MB-2GB); S3 mirror streamed with 8 workers, resume-safe.
Run before preprocessing so the 19-ch spatial broadcast + window builder work
on a second, independent seizure corpus (cross-dataset validation vs CHB-MIT).
"""
import os, re, glob, shutil, argparse
import concurrent.futures as cf
import urllib.request, time, random

RAW = "/Users/daxu/software/bci-fm/data/raw/siena"
BASE = "https://physionet.org/files/siena-scalp-eeg/1.0.0"
S3 = "https://physionet-open.s3.amazonaws.com/siena-scalp-eeg/1.0.0"
MIN_SIZE_RM = 300_000          # if existing file < this, re-fetch (partial)
MIN_SIZE_LIST = 500            # Seizures-list txts are 1-2KB; never use EDF floor

def floor_for(fname):
    return MIN_SIZE_RM if fname.lower().endswith(".edf") else MIN_SIZE_LIST
PATIENTS = ["PN00", "PN01", "PN03", "PN05", "PN06", "PN07", "PN09", "PN10",
            "PN11", "PN12", "PN13", "PN14", "PN16", "PN17"]


def list_patient(p):
    url = f"{BASE}/{p}/"
    html = urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
        timeout=30).read().decode("utf-8", "ignore")
    edfs = sorted(set(re.findall(r'href="([^"]+\.edf)"', html)))
    lists = [f for f in sorted(set(re.findall(r'href="([^"]+)"', html)))
             if "Seizures-list" in f]
    return edfs + lists


def fetch_one(args):
    p, fname = args
    d = os.path.join(RAW, p)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, fname)
    floor = floor_for(fname)
    if os.path.exists(dst) and os.path.getsize(dst) >= floor:
        return (f"{p}/{fname}", "have")
    tmp = dst + ".part"
    url = f"{S3}/{p}/{fname}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            s = os.path.getsize(tmp)
            if s < floor:
                os.remove(tmp)
                return (f"{p}/{fname}", f"toosmall:{s}")
            os.replace(tmp, dst)
            return (f"{p}/{fname}", f"ok:{s >> 20}MB")
        except Exception as e:
            if attempt == 3:
                if os.path.exists(tmp):
                    os.remove(tmp)
                return (f"{p}/{fname}", f"fail:{type(e).__name__}")
            time.sleep(4 + attempt * 4)
    return (f"{p}/{fname}", "fail")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", default="",
                    help="comma-separated PN ids (default: all 14)")
    args = ap.parse_args()
    only = {s.strip() for s in args.patients.split(",") if s.strip()}
    todo = [p for p in PATIENTS if not only or p in only]
    tasks = []
    for p in todo:
        d = os.path.join(RAW, p)
        try:
            fs = list_patient(p)
        except Exception as e:
            print(f"{p}: list fail {e}", flush=True)
            continue
        for f in fs:
            tasks.append((p, f))
    random.shuffle(tasks)
    print(f"{len(todo)} patients, {len(tasks)} files", flush=True)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(fetch_one, tasks):
            done += 1
            print(f"[{done}/{len(tasks)}] {res[0]}: {res[1]}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
