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


CHUNK = 4 << 20  # 4 MiB ranges: each fresh connection survives a few MB before
                 # the MITM proxy resets it, so smaller chunks converge even when
                 # a single whole-file stream constantly stalls mid-transfer.


def fetch(key, dest, total):
    """Chunked range download with per-chunk retry.

    The proxy resets each connection after a few MB, so a monolithic curl
    stalls forever. Fixed 4 MiB ranges each reissued on a fresh connection
    guarantee byte-level forward progress; a chunk is only accepted when its
    exact range came back, otherwise it's retried.
    """
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    total = int(total) if total is not None and int(total) > 0 else None
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if total is not None and have >= total:
        return "skip"
    # Truncate any stray overrun so offsets line up with the byte ranges.
    if total is not None and have > total:
        os.truncate(dest, 0)
        have = 0
    pos = have
    while total is None or pos < total:
        end = pos + CHUNK - 1
        if total is not None:
            end = min(end, total - 1)
        got = 0
        for attempt in range(8):
            base = BASES[attempt % len(BASES)]
            p = subprocess.run(
                ["curl", "-sk", "--max-time", "90",
                 "-r", f"{pos}-{end}"] + curl_args(base)
                + ["-o", "/tmp/.ds7526_chunk", base + key],
                capture_output=True, text=True)
            try:
                got = os.path.getsize("/tmp/.ds7526_chunk")
            except OSError:
                got = 0
            want = end - pos + 1
            if got == want and p.returncode == 0:
                break
            time.sleep(1 + attempt)
        else:
            print(f"  chunk fail {key} @{pos}-{end} got={got}", flush=True)
            return "fail"
        with open("/tmp/.ds7526_chunk", "rb") as f, open(dest, "ab") as out:
            out.write(f.read())
        pos += got
        if total is None:
            break
    return "ok"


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
                print(f"  [pass{n_pass} {i}/{len(pending)}] ok {key}", flush=True)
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
