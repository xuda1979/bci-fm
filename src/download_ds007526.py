"""Resume-capable downloader for OpenNeuro ds007526 (PD rest + walking EEG).

Downloads only the resting-state *_eeg.set files (self-contained) plus
participants.tsv. Skips files already at full size. Retries with Range resume
because the S3 endpoint occasionally resets mid-transfer.
"""
import os
import re
import sys
import time
import urllib.request

ROOT = "data/raw/ds007526"
# Regional endpoint: the default s3.amazonaws.com DNS is intermittently dead
# in this environment while s3.us-east-1.amazonaws.com resolves reliably.
BASES = [
    "https://s3.us-east-1.amazonaws.com/openneuro.org/",
    "https://s3.amazonaws.com/openneuro.org/",
]
LIST = "/tmp/ds7526_sets.txt"


def size(remote_key):
    last = None
    for base in BASES:
        try:
            req = urllib.request.Request(base + remote_key, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(r.headers["Content-Length"])
        except Exception as e:
            last = e
    raise last


def fetch(key, dest, total):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if total is not None and have >= total and total > 0:
        return "skip"
    for attempt in range(12):
        base = BASES[attempt % len(BASES)]
        try:
            hdr = {} if have == 0 else {"Range": f"bytes={have}-"}
            req = urllib.request.Request(base + key, headers=hdr)
            with urllib.request.urlopen(req, timeout=180) as r, open(dest, "ab") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            size_now = os.path.getsize(dest)
            # verified complete if we know the size and reached it
            if total is not None and total > 0 and size_now >= total:
                return "ok"
            if total is None and size_now > 0:
                return "ok"  # GET-to-EOF with unknown size: trust EOF
            have = size_now
        except Exception as e:  # transient S3 reset / timeout
            print(f"  retry {attempt} {base.split('/')[2]} {key}: {e}", flush=True)
            time.sleep(2 + attempt)
            have = os.path.getsize(dest) if os.path.exists(dest) else 0
    return "fail"


def get_size(key, tries=5):
    for attempt in range(tries):
        try:
            return size(key)
        except Exception as e:
            print(f"  HEAD retry {attempt} {key}: {e}", flush=True)
            time.sleep(2 + attempt)
    return None


def main():
    keys = [k.strip() for k in open(LIST) if k.strip()]
    rest = [k for k in keys if "task-rest" in k]
    print(f"{len(rest)} rest .set files", flush=True)
    n_ok = n_skip = n_fail = 0
    for i, key in enumerate(rest, 1):
        dest = os.path.join(ROOT, key)
        try:
            total = size(key)
        except Exception as e:
            print(f"[{i}] HEAD fail {key}: {e}", flush=True)
            n_fail += 1
            continue
        res = fetch(key, dest, total)
        if res == "ok":
            n_ok += 1
        elif res == "skip":
            n_skip += 1
        else:
            n_fail += 1
        if i % 10 == 0 or res == "fail":
            print(f"[{i}/{len(rest)}] ok={n_ok} skip={n_skip} fail={n_fail} {key}",
                  flush=True)
    print(f"DONE ok={n_ok} skip={n_skip} fail={n_fail}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
