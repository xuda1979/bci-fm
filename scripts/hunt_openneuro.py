#!/usr/bin/env python3
"""Discover OpenNeuro EEG datasets for NEW disease categories.

Route (proven for ds009198): DataCite free-text query -> extract dsXXXXXX IDs
from DOI/titles/descriptions -> probe S3 mirror listing for EEG feasibility
(edf/set/bdf/vhdr/fif blob count + total size) -> fetch participants.tsv to
check subject-level class labels.

Prints a compact candidate table. Read-only (no downloads of raw EEG).
"""
import argparse
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import json

S3 = "https://s3.amazonaws.com/openneuro.org/"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
EEG_EXT = (".edf", ".set", ".bdf", ".vhdr", ".vmrk", ".dat", ".fif", ".eeg")


def datacite(query, size=40):
    url = ("https://api.datacite.org/dois?query=" + urllib.parse.quote(query)
           + f"&page[size]={size}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    d = json.loads(urllib.request.urlopen(req, timeout=45).read())
    out = []
    for it in d.get("data", []):
        att = it["attributes"]
        blob = json.dumps({
            "doi": att.get("doi"),
            "titles": att.get("titles"),
            "descriptions": att.get("descriptions"),
            "publisher": att.get("publisher"),
            "url": att.get("url"),
        }, ensure_ascii=False)[:4000]
        out.append((att.get("doi", ""), blob))
    return out


def iter_keys(prefix):
    keys = []
    token = None
    while True:
        url = S3 + f"?list-type=2&max-keys=1000&prefix={prefix}"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        root = ET.fromstring(urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
            timeout=60).read())
        for c in root.findall("s:Contents", NS):
            keys.append((c.find("s:Key", NS).text,
                         int(c.find("s:Size", NS).text)))
        mt = root.find("s:NextContinuationToken", NS)
        if mt is None or not mt.text:
            break
        token = mt.text
    return keys


def fetch_meta(ds, fname, maxb=20000):
    try:
        data = urllib.request.urlopen(
            urllib.request.Request(S3 + f"{ds}/{fname}",
                                   headers={"User-Agent": "Mozilla/5.0"}),
            timeout=45).read(maxb)
        return data.decode("utf-8", "replace")
    except Exception:
        return None


def probe(ds):
    try:
        keys = iter_keys(ds + "/")
    except Exception as e:
        return {"error": str(e)[:80]}
    eeg = []
    total = 0
    for k, s in keys:
        total += s
        if k.lower().endswith(EEG_EXT):
            eeg.append((k, s))
    meta = {"eeg_files": len(eeg), "eeg_bytes": sum(s for _, s in eeg),
            "total_bytes": total, "all_files": len(keys)}
    parts = sorted({k.split("/")[0] for k, _ in keys})
    meta["sub_prefixes"] = len(parts)
    p = fetch_meta(ds, "participants.tsv")
    meta["participants"] = (p[:1500] if p else None)
    d = fetch_meta(ds, "dataset_description.json")
    if d:
        try:
            dd = json.loads(d)
            meta["name"] = dd.get("Name", dd.get("name", ""))
            meta["license"] = dd.get("License", "")
        except Exception:
            meta["name"] = d[:120]
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diseases", default="autism EEG,migraine EEG,"
                    "stroke EEG,bipolar EEG,dementia EEG,insomnia EEG,"
                    "cerebral palsy EEG,ALS EEG,myoclonus EEG")
    args = ap.parse_args()
    for disease in [d.strip() for d in args.diseases.split(",") if d.strip()]:
        print(f"\n=== {disease} ===")
        try:
            items = datacite(disease)
        except Exception as e:
            print("  datacite ERR:", str(e)[:80])
            continue
        ds_ids = set()
        for doi, blob in items:
            for m in re.findall(r"ds\d{6,7}", blob):
                ds_ids.add(m)
            if re.search(r"openneuro", blob, re.I) and re.search(r"\bds\d{5,}\b", blob):
                for m in re.findall(r"\bds\d{5,}\b", blob):
                    ds_ids.add(m)
        print(f"  {len(items)} DOIs, {len(ds_ids)} ds IDs: {sorted(ds_ids)[:12]}")
        for ds in sorted(ds_ids)[:8]:
            meta = probe(ds)
            if meta.get("error"):
                print(f"  {ds}: ERR {meta['error']}")
                continue
            name = (meta.get("name") or "")[:60]
            print(f"  {ds}: {name} | eeg_files={meta['eeg_files']} "
                  f"eeg={meta['eeg_bytes']/1e9:.1f}GB total={meta['total_bytes']/1e9:.1f}GB")
            tp = meta.get("participants")
            if tp:
                first = tp.splitlines()[:3]
                print("    participants.tsv:", " | ".join(first)[:220])
            time.sleep(0.5)


if __name__ == "__main__":
    main()
