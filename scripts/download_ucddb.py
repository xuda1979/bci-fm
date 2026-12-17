#!/usr/bin/env python3
"""Download UCDDB sleep-apnea database (PhysioNet ucddb/1.0.0).

UCD Sleep Apnea Database: 25 full-night PSG records (.rec = EDF format) with
EEG (C3A2/C4A1), EOG, EMG, ECG, SpO2, airflow, ribcage/abdo, body position,
plus per-subject respiratory-event lists (_respevt.txt) and sleep stages
(_stage.txt). SubjectDetails.xls carries the clinical PSG AHI (apnea-hypopnea
index) used to define the apnea-severity label.

Already present: RECORDS, SubjectDetails.xls, ucddb002.* (first record).
This script completes the remaining 24. Resume-safe: skips complete files
(existing size > 1 MB). Streams the S3 mirror with a small thread pool.
"""
import os, shutil, argparse
import concurrent.futures as cf
import urllib.request

RAW = "/Users/daxu/software/bci-fm/data/raw/ucddb"
S3 = "https://physionet-open.s3.amazonaws.com/ucddb/1.0.0"
MIN_REC = 10_000_000   # .rec EDFs are ~20-34 MB; anything smaller is partial


def records():
    ids = []
    with open(os.path.join(RAW, "RECORDS")) as f:
        for line in f:
            line = line.strip()
            if line.endswith(".rec"):
                ids.append(line[:-4])     # ucddb002, ...
    return sorted(set(ids))


def fetch_one(sub):
    have = 0
    for ext, floor in ((".rec", MIN_REC), ("_respevt.txt", 200), ("_stage.txt", 200)):
        fname = sub + ext
        dst = os.path.join(RAW, fname)
        if os.path.exists(dst) and os.path.getsize(dst) >= floor:
            have += 1
            continue
        tmp = dst + ".part"
        url = f"{S3}/{fname}"
        ok = False
        for _ in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                os.replace(tmp, dst)
                have += 1
                ok = True
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
            except Exception:
                continue
        if not ok and os.path.exists(tmp):
            os.remove(tmp)
    return sub, have


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    subs = records()
    print(f"records: {len(subs)}")
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for sub, n in ex.map(fetch_one, subs):
            print(f"  {sub}: {n}/3 files")
    total = sum(os.path.getsize(os.path.join(RAW, s + ".rec"))
                for s in subs if os.path.exists(os.path.join(RAW, s + ".rec")))
    print(f"total .rec bytes: {total/1e6:.0f} MB")


if __name__ == "__main__":
    main()
