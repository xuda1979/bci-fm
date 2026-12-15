#!/usr/bin/env python3
"""Download sleep-telemetry (ST) EDFs from Sleep-EDF Expanded (physionet.org).

ST = daytime recordings, same Fpz-Cz/Pz-Oz 2-channel format as the cassette
(SC) set -> feeds the same 19-channel unified preprocessing without changes.
Skips existing files; resume-safe (.part + retry); 8 parallel workers.
"""
import os, re, glob, shutil, argparse
import concurrent.futures as cf
import urllib.request, time, random

RAW = "/Users/daxu/software/bci-fm/data/raw/sleep_edf_st"
PAGE = "https://physionet.org/files/sleep-edfx/1.0.0/sleep-telemetry/{fname}"
MIN_SIZE_B = 200_000          # ST PSG EDFs are >= ~15MB; hypnograms are tiny
MIN_SIZE_HYP = 2_000          # hypnogram EDFs are ~4KB annotation files
MIN_SIZE_RM = 500_000         # if existing file < this, re-fetch (partial)


def floor_for(fname):
    return MIN_SIZE_HYP if "Hypnogram" in fname else MIN_SIZE_B


def list_files():
    html = urllib.request.urlopen(
        urllib.request.Request(PAGE.format(fname=""),
                               headers={"User-Agent": "Mozilla/5.0"}),
        timeout=30).read().decode("utf-8", "ignore")
    return sorted(set(re.findall(r'href="([^"]+\.edf)"', html)))


def fetch_one(fname):
    dst = os.path.join(RAW, fname)
    floor = floor_for(fname)
    if os.path.exists(dst) and os.path.getsize(dst) >= floor:
        return (fname, "have")
    tmp = dst + ".part"
    url = PAGE.format(fname=fname)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            s = os.path.getsize(tmp)
            if s < floor:
                os.remove(tmp)
                return (fname, f"toosmall:{s}")
            os.replace(tmp, dst)
            return (fname, f"ok:{s >> 20}MB")
        except Exception as e:
            if attempt == 2:
                if os.path.exists(tmp):
                    os.remove(tmp)
                return (fname, f"fail:{type(e).__name__}")
            time.sleep(3 + attempt * 3)
    return (fname, "fail")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="",
                    help="comma-separated file prefixes to fetch (default: all)")
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    files = list_files()
    if args.only:
        pref = {s.strip() for s in args.only.split(",") if s.strip()}
        files = [f for f in files if any(f.startswith(p) for p in pref)]
    if not files:
        print("no files to fetch")
        return
    random.shuffle(files)
    print(f"{len(files)} files", flush=True)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(fetch_one, files):
            done += 1
            print(f"[{done}/{len(files)}] {res[0]}: {res[1]}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
