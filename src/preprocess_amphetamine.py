#!/usr/bin/env python3
"""Streaming preprocess OpenNeuro ds003987 (amphetamine dose: Placebo / 10 mg / 20 mg).

23 healthy adults, 3 sessions each (counterbalanced drug order), 5-CCPT task + PST,
~51 min EEG per recording, 71-ch BioSemi (500 Hz), EEGLAB .set/.fdt on OpenNeuro.

Label: per-subject session->drug map in participants.tsv (Sess1/2/3_Drug columns
correspond to ses-01/02/03). 3-class: 0=Placebo, 1=10 mg, 2=20 mg.

Streaming: download .set+.fdt (one recording ~435 MB) per worker, keep only the 19
canonical 10-20 channels, bandpass 0.5-45 Hz, resample 200 Hz, z-score per 1 s
window, delete raw immediately.

Usage:
  python3 src/preprocess_amphetamine.py --workers 2 --max-win-per-rec 300
"""
import argparse, io, csv, os, sys, time, urllib.request, urllib.error, urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

# --- DNS resilience: local resolver (hotspot) flaps; fall back to raw UDP DNS ---
_DNS_CACHE = {}
_DNS_ROT = {}


def _udp_dns_resolve(host, server="8.8.8.8", timeout=5):
    import socket, struct, random
    tid = random.randint(0, 65535)
    q = struct.pack(">HHHHHH", tid, 0x0100, 1, 0, 0, 0)
    for part in host.split("."):
        q += bytes([len(part)]) + part.encode()
    q += b"\x00" + struct.pack(">HH", 1, 1)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    try:
        s.sendto(q, (server, 53))
        data, _ = s.recvfrom(2048)
    finally:
        s.close()
    ancount = struct.unpack(">H", data[6:8])[0]
    ips, i = [], 12
    while data[i] != 0:
        i += data[i] + 1
    i += 5
    for _ in range(ancount):
        if data[i] & 0xC0 == 0xC0:
            i += 2
        else:
            while data[i] != 0:
                i += data[i] + 1
            i += 1
        rtype, _rclass, _ttl, rdlen = struct.unpack(">HHIH", data[i:i + 10])
        i += 10
        if rtype == 1 and rdlen == 4:
            ips.append(".".join(map(str, data[i:i + 4])))
        i += rdlen
    if not ips:
        raise OSError(f"no A record for {host}")
    return ips


def _patched_getaddrinfo(host, port, *a, **kw):
    import socket, itertools
    if host not in _DNS_CACHE:
        try:
            infos = socket._original_getaddrinfo(host, port, *a, **kw)
            _DNS_CACHE[host] = [i[4][0] for i in infos if i[0] == socket.AF_INET] or None
        except OSError:
            _DNS_CACHE[host] = None
    if _DNS_CACHE[host] is None:
        _DNS_CACHE[host] = _udp_dns_resolve(host)
    ips = _DNS_CACHE[host]
    rot = _DNS_ROT.setdefault(host, itertools.count())
    ip = ips[next(rot) % len(ips)]  # rotate across addresses
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]


def _install_dns_fallback():
    import socket
    if not hasattr(socket, "_original_getaddrinfo"):
        socket._original_getaddrinfo = socket.getaddrinfo
        socket.getaddrinfo = _patched_getaddrinfo

S3 = "https://s3.amazonaws.com/openneuro.org/"
DS = "ds003987"
OUT = "data/processed_unified/amphetamine.npz"
WORKDIR = "data/raw/ds003987"
CANON = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
         "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz"]
# alternate legacy names that may appear
ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
LABEL_MAP = {"Placebo": 0, "10 mg": 1, "20 mg": 2}
FS = 200
WIN = FS  # 1 s windows


def fetch(url, timeout=120, retries=5):
    for a in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                exp = r.headers.get("Content-Length")
                data = r.read()
            if exp is not None and len(data) != int(exp):
                raise IOError(f"short read {len(data)}!={exp}")
            return data
        except Exception as e:  # noqa: BLE001
            if a == retries - 1:
                raise
            time.sleep(2 + 2 * a)
    return b""


def load_session_drug_map():
    """Return {(sub, ses_int): label_int}."""
    txt = fetch(S3 + f"{DS}/participants.tsv").decode()
    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
    m = {}
    for r in rows:
        sub = r["participant_id"].strip()
        for k in (1, 2, 3):
            drug = r.get(f"Sess{k}_Drug", "").strip()
            if drug in LABEL_MAP:
                m[(sub, k)] = LABEL_MAP[drug]
    return m


def list_recordings():
    """Return list of (sub, ses_int, set_key) for all eeg .set files."""
    import re
    keys = []
    token = None
    while True:
        url = S3 + f"?list-type=2&prefix={DS}/&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        xml = fetch(url).decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            break
        token = m.group(1)
    out = []
    for k in keys:
        if not k.endswith("_eeg.set"):
            continue
        mm = re.search(r"(sub-[^/]+)/ses-(\d+)/", k)
        if not mm:
            continue
        out.append((mm.group(1), int(mm.group(2)), k))
    return out


# --- Resume cache: keep per-recording windows so progress survives flaps ---
CACHE_DIR = "data/raw/ds003987_wincache"


def process_one(args):
    sub, ses, set_key, label = args
    import mne
    mne.set_log_level("ERROR")
    os.makedirs(WORKDIR, exist_ok=True)
    _install_dns_fallback()
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{sub}_ses-{ses:02d}.npy")
    if os.path.exists(cache_path):
        wins = np.load(cache_path)
        return sub, ses, label, wins, None
    base = os.path.basename(set_key)
    local_set = os.path.join(WORKDIR, base)
    local_fdt = local_set[:-4] + ".fdt"
    wins = []
    try:
        open(local_set, "wb").write(fetch(S3 + set_key, timeout=180))
        fdt_key = set_key[:-4] + ".fdt"
        open(local_fdt, "wb").write(fetch(S3 + fdt_key, timeout=300))
        raw = mne.io.read_raw_eeglab(local_set, preload=True, verbose="ERROR")
        # channel mapping
        name_map = {c: c for c in raw.ch_names}
        for old, new in ALIAS.items():
            if old in raw.ch_names and new not in raw.ch_names:
                name_map[old] = new
        picks = []
        for c in CANON:
            if c in name_map.values():
                src = [k for k, v in name_map.items() if v == c][0]
                picks.append(src)
        if len(picks) != 19:
            return sub, ses, label, 0, f"only {len(picks)}/19 channels"
        raw.pick(picks)
        raw.reorder_channels([k for k in CANON if k in raw.ch_names])
        raw.filter(0.5, 45.0, verbose="ERROR")
        raw.resample(FS, verbose="ERROR")
        data = raw.get_data().astype(np.float32)  # (19, T)
        T = data.shape[1]
        n = min(T // WIN, 300)  # cap per recording
        if n <= 0:
            return sub, ses, label, 0, "too short"
        # evenly spaced windows
        idx = np.linspace(0, T - WIN, n).astype(int)
        seg = np.stack([data[:, i:i + WIN] for i in idx])  # (n,19,WIN)
        mu = seg.mean(axis=2, keepdims=True)
        sd = seg.std(axis=2, keepdims=True) + 1e-6
        seg = (seg - mu) / sd
        wins = seg.astype(np.float16)
        np.save(cache_path, wins)
        return sub, ses, label, wins, None
    except Exception as e:  # noqa: BLE001
        return sub, ses, label, None, f"{type(e).__name__}: {e}"
    finally:
        for p in (local_set, local_fdt):
            try:
                os.remove(p)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-win-per-rec", type=int, default=300)
    args = ap.parse_args()
    import urllib.parse  # noqa: F401  (used in list_recordings via module global)

    _install_dns_fallback()
    smap = load_session_drug_map()
    recs = list_recordings()
    tasks = []
    for sub, ses, key in recs:
        lab = smap.get((sub, ses))
        if lab is None:
            continue
        tasks.append((sub, ses, key, lab))
    print(f"recordings: {len(tasks)} (from {len(recs)} set files)", flush=True)

    xs, ys, groups = [], [], []
    subj_index = {}
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, t): t for t in tasks}
        for fut in as_completed(futs):
            sub, ses, label, wins, err = fut.result()
            done += 1
            if err:
                print(f"[{done}/{len(tasks)}] FAIL {sub} ses-{ses:02d}: {err}", flush=True)
                continue
            if sub not in subj_index:
                subj_index[sub] = len(subj_index)
            xs.append(wins)
            ys.append(np.full(len(wins), label, dtype=np.int64))
            groups.append(np.full(len(wins), subj_index[sub], dtype=np.int64))
            print(f"[{done}/{len(tasks)}] {sub} ses-{ses:02d} lab={label} n={len(wins)} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    g = np.concatenate(groups, axis=0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, x=x, y=y, groups=g)
    print(f"saved {OUT}: x={x.shape} y={np.bincount(y).tolist()} subjects={len(subj_index)}",
          flush=True)


if __name__ == "__main__":
    main()
