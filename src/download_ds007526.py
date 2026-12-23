"""Resume-capable downloader for OpenNeuro ds007526 (PD rest + walking EEG).

Downloads only the resting-state *_eeg.set files (self-contained) plus
participants.tsv. Skips files already at full size. Uses the curl CLI rather
than python urllib because this environment routes traffic through a MITM
proxy whose self-signed CA python rejects but curl (system trust store) accepts.
Resumes with Range on partial files; retries across two S3 endpoints.
"""
import os
import socket
import subprocess
import sys
import time

ROOT = "data/raw/ds007526"
# Regional endpoint. DNS in this environment is intermittently dead (rc=6) even
# though the host resolves via a different resolver path, so we pin the IP with
# curl --resolve to bypass DNS lookups entirely.
HOST = "s3.us-east-1.amazonaws.com"
BASES = [
    "https://s3.us-east-1.amazonaws.com/openneuro.org/",
    "https://s3.amazonaws.com/openneuro.org/",
]
LIST = "/tmp/ds7526_sets.txt"
MANIFEST = "/tmp/ds7526_manifest.json"   # key -> content-length (cache)

# host -> pinned IP for --resolve; refreshed on DNS timeout.
_PIN = {}


def resolve_pin(host):
    if host in _PIN:
        return _PIN[host]
    for attempt in range(6):
        try:
            ip = socket.gethostbyname(host)
            _PIN[host] = ip
            return ip
        except Exception:
            time.sleep(2 + attempt)
    return None


def curl_args(base_url):
    """Build the host-pinning args for a given base URL."""
    host = base_url.split("/")[2]
    ip = resolve_pin(host)
    if ip:
        return ["--resolve", f"{host}:443:{ip}"]
    return []


def load_manifest():
    import json
    if os.path.exists(MANIFEST):
        try:
            return json.load(open(MANIFEST))
        except Exception:
            pass
    return {}


def save_manifest(m):
    import json
    json.dump(m, open(MANIFEST, "w"))


def size(remote_key):
    return int(curl_size(remote_key))


def curl_size(remote_key):
    last = ""
    for base in BASES:
        p = subprocess.run(
            ["curl", "-skIL", "--max-time", "60"] + curl_args(base) + [base + remote_key],
            capture_output=True, text=True)
        # last Content-Length in the header block is the real object size
        cls = [ln.split(":", 1)[1].strip() for ln in p.stdout.splitlines()
               if ln.lower().startswith("content-length:")]
        numeric = [c for c in cls if c.isdigit()]
        if p.returncode == 0 and numeric:
            return numeric[-1]
        last = f"rc={p.returncode} {p.stderr.strip()[:80]}"
    raise RuntimeError(last or "no size")


def fetch(key, dest, total):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if total is not None and total > 0 and have >= total:
        return "skip"
    for attempt in range(12):
        base = BASES[attempt % len(BASES)]
        # curl -C - resumes from current file size when the file exists
        p = subprocess.run(
            ["curl", "-sL", "--fail", "-C", "-", "--max-time", "240",
             "--retry", "2"] + curl_args(base) + ["-o", dest, base + key],
            capture_output=True, text=True)
        now = os.path.getsize(dest) if os.path.exists(dest) else 0
        if total is not None and total > 0 and now >= total:
            return "ok"
        if p.returncode != 0:
            print(f"  retry {attempt} {base.split('/')[2]} {key}: "
                  f"rc={p.returncode} {p.stderr.strip()[:80]}", flush=True)
        time.sleep(2 + attempt)
    return "fail"


def main():
    keys = [k.strip() for k in open(LIST) if k.strip()]
    rest = [k for k in keys if "task-rest" in k]
    print(f"{len(rest)} rest .set files", flush=True)
    # Multi-pass: DNS to the S3 endpoint is intermittently dead here, so a
    # single pass drops files. Revisit only the not-yet-complete set until all
    # files are present or a pass makes zero progress (then back off).
    manifest = load_manifest()
    pending = list(rest)
    n_pass = 0
    while pending:
        n_pass += 1
        still = []
        n_ok = n_skip = 0
        for i, key in enumerate(pending, 1):
            dest = os.path.join(ROOT, key)
            have = os.path.getsize(dest) if os.path.exists(dest) else 0
            # Use cached size first so a down DNS doesn't force a HEAD.
            total = manifest.get(key)
            if total is None:
                try:
                    total = size(key)
                    manifest[key] = total
                    save_manifest(manifest)
                except Exception as e:
                    print(f"  [pass{n_pass} {i}] HEAD fail {key}: {e}", flush=True)
                    total = None
            if total is not None and int(total) > 0 and have >= int(total):
                n_skip += 1
                continue
            res = fetch(key, dest, total)
            if res == "ok":
                n_ok += 1
            elif res == "skip":
                n_skip += 1
            else:
                still.append(key)
        print(f"PASS {n_pass}: ok={n_ok} skip={n_skip} fail={len(still)} "
              f"pending={len(still)}/{len(rest)}", flush=True)
        if not still:
            break
        if n_ok == 0:                       # zero progress: endpoint is down
            wait = min(60 * n_pass, 300)
            print(f"  no progress, sleeping {wait}s before retry", flush=True)
            time.sleep(wait)
        pending = still
    print(f"DONE: all {len(rest)} files present after {n_pass} pass(es)",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
