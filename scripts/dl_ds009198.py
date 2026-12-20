#!/usr/bin/env python3
"""Parallel download of OpenNeuro ds009198 (COVID-19 survivors resting EEG).

173 EDFs (~6-8 MB each, ~1.1 GiB total) + participants.tsv already fetched.
S3 supports range fetches so each file is pulled by 2 concurrent curl
range-chunks with `-C -` resume; sizes verified after assembly.

Usage:
  python3 scripts/dl_ds009198.py [--workers N] [--chunks M]
"""
import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BASE = "https://s3.amazonaws.com/openneuro.org/"
OUT = "data/raw/ds009198"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def iter_keys(prefix):
    """Yield {Key, Size} for all keys under prefix (paged)."""
    token = None
    while True:
        url = f"{BASE}?list-type=2&max-keys=1000&prefix={prefix}"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        root = ET.fromstring(urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
            timeout=60).read())
        for c in root.findall("s:Contents", NS):
            key = c.find("s:Key", NS).text
            size = int(c.find("s:Size", NS).text)
            yield key, size
        mt = root.find("s:NextContinuationToken", NS)
        if mt is None or not mt.text:
            break
        token = mt.text


def fetch(kv):
    k, size = kv
    if not k.endswith(".edf"):
        return ("skip", k)
    sub = k.split("/")[0]
    dst = os.path.join(OUT, k.split("/")[-1])
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return ("ok", sub)
    url = BASE + k
    # 2 concurrent range chunks per file, -C - resume
    span = size if size else 0
    half1 = span // 2
    chunks = [(0, half1 - 1), (half1, span - 1)] if span > 0 else [(0, -1)]
    for attempt in range(6):
        ok = True
        for (lo, hi) in chunks:
            if span <= 0:
                break
            part = f"{dst}.part{lo}"
            if os.path.exists(part) and os.path.getsize(part) == hi - lo + 1:
                continue
            if hi < lo:
                continue
            cmd = ["curl", "-s", "--retry", "4", "--max-time", "300",
                   "-r", f"{lo}-{hi}", "-o", part, "-C", "-", url]
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode != 0:
                ok = False
                break
            actual = os.path.getsize(part) if os.path.exists(part) else 0
            if actual != hi - lo + 1:
                ok = False
                break
        if ok:
            break
        import time
        time.sleep(3)
    if not ok:
        return ("fail", sub)
    # assemble
    if span > 0:
        with open(dst, "wb") as fh:
            for (lo, hi) in chunks:
                part = f"{dst}.part{lo}"
                with open(part, "rb") as pf:
                    fh.write(pf.read())
                os.remove(part)
    if os.path.getsize(dst) != size:
        os.remove(dst)
        return ("fail-size", sub)
    return ("ok", sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    keys = [(k, s) for k, s in iter_keys("ds009198/") if k.endswith(".edf")]
    print(f"{len(keys)} EDF keys", flush=True)
    stats = {"ok": 0, "skip": 0, "fail": 0, "fail-size": 0}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, kv): kv for kv in keys}
        for n, fut in enumerate(cf.as_completed(futs), 1):
            st, sub = fut.result()
            stats[st if st in stats else "fail"] += 1
            if n % 10 == 0 or st.startswith("fail"):
                print(f"  [{n}/{len(keys)}] {st} {sub} {stats}", flush=True)
    print("DONE", stats, flush=True)


if __name__ == "__main__":
    main()
