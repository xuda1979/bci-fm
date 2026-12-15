"""Download OpenNeuro ds003490 (Cavanagh Parkinson's auditory oddball + rest).

50 subjects (PD / CTL), EEGLAB .set/.fdt format, CC0 license.
Source: https://s3.amazonaws.com/openneuro.org/ds003490/...
"""
import argparse
import os
import re
import socket
import time
import urllib.request
import urllib.parse

socket.setdefaulttimeout(45)
BASE = "https://s3.amazonaws.com/openneuro.org/"


def iter_keys(prefix):
    token = None
    while True:
        url = f"{BASE}?list-type=2&max-keys=1000&prefix={prefix}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = urllib.request.urlopen(url, timeout=60).read().decode()
        for k in re.findall(r"<Key>([^<]+)</Key>", xml):
            yield k
        m = re.findall(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            break
        token = m[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/ds003490")
    ap.add_argument("--subjects", default="",
                    help="comma-separated sub-ids (default: all)")
    ap.add_argument("--rest-only", type=int, default=0,
                    help="1: download only task-Rest files of each subject")
    ap.add_argument("--session", default="",
                    help="only this session dir, e.g. ses-01")
    args = ap.parse_args()
    only = {s.strip() for s in args.subjects.split(",") if s.strip()}

    keys = [k for k in iter_keys("ds003490/")
            if k.endswith((".set", ".fdt", ".tsv", ".json"))]
    if args.rest_only:
        keys = [k for k in keys if "task-Rest" in k]
    if args.session:
        keys = [k for k in keys if f"/{args.session}/" in k]
    print(f"{len(keys)} files to consider", flush=True)
    dl = 0
    for k in keys:
        parts = k.split("/")
        if len(parts) >= 2 and parts[1].startswith("sub-"):
            if only and parts[1] not in only:
                continue
        dst = os.path.join(args.out, *parts[1:])  # strip "ds003490/" prefix
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        url = BASE + k
        ok = False
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(url, dst)
                ok = True
                break
            except Exception as e:
                print(f"  retry {attempt} {k}: {e}", flush=True)
                time.sleep(2)
        if ok:
            dl += 1
            print(f"  {k} -> {dst}", flush=True)
    print(f"downloaded {dl} new files", flush=True)


if __name__ == "__main__":
    main()
