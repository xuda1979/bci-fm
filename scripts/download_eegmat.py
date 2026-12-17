#!/usr/bin/env python3
"""Download PhysioNet eegmat (EEG during mental arithmetic), 72 EDFs."""
import os, sys, urllib.request
BASE = "https://physionet.org/files/eegmat/1.0.0"
OUT = "data/raw/eegmat"
os.makedirs(OUT, exist_ok=True)
recs = urllib.request.urlopen(f"{BASE}/RECORDS", timeout=30).read().decode().split()
for i, name in enumerate(recs, 1):
    dst = os.path.join(OUT, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000:
        continue
    try:
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as r, open(dst, "wb") as f:
            f.write(r.read())
        print(f"[{i}/{len(recs)}] {name}", flush=True)
    except Exception as e:
        print(f"[{i}/{len(recs)}] {name} FAIL {e}", flush=True)
