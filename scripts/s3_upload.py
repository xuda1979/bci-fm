#!/usr/bin/env python3
"""Upload large files to the Huanxin project bucket via v2-signed chunked PUTs.

The iner.aihuanxin.cn proxy rejects sigv4 (SHA mismatch) and caps single PUT
bodies (413 above ~100MB), so we upload in <=96MB parts as separate objects
{key}.part000 ... and reassemble on the box with cat.

Usage: python3 scripts/s3_upload.py <local_path> <s3_key> [part_mb]
"""
import os
import sys
import time

import boto3
from botocore.client import Config

ENDPOINT = os.environ.get("S3_ENDPOINT", "https://iner.aihuanxin.cn")
AK = os.environ.get("S3_AK")
SK = os.environ.get("S3_SK")
BUCKET = os.environ.get("S3_BUCKET", "jtdlp-21b4208dde424e96b159362ef49c9c96")

if not AK or not SK:
    sys.exit("Set S3_AK and S3_SK environment variables before uploading.")


def main():
    local = sys.argv[1]
    key = sys.argv[2]
    part_mb = int(sys.argv[3]) if len(sys.argv) > 3 else 96

    s3 = boto3.client("s3", endpoint_url=ENDPOINT,
                      aws_access_key_id=AK, aws_secret_access_key=SK,
                      config=Config(signature_version="s3", retries={"max_attempts": 3}),
                      region_name="us-east-1")

    part_size = part_mb * 1024 * 1024
    total = 0
    t0 = time.time()
    nparts = 0
    with open(local, "rb") as f:
        while True:
            chunk = f.read(part_size)
            if not chunk:
                break
            pkey = f"{key}.part{nparts:03d}"
            for attempt in range(3):
                try:
                    s3.put_object(Bucket=BUCKET, Key=pkey, Body=chunk)
                    break
                except Exception as e:
                    print(f"part {nparts} attempt {attempt} err: {e}", flush=True)
                    time.sleep(3 * (attempt + 1))
            else:
                sys.exit(f"FAILED at part {nparts}")
            total += len(chunk)
            nparts += 1
            dt = time.time() - t0
            print(f"part {nparts} uploaded, {total/1e6:.0f}MB total, "
                  f"{total/1e6/dt:.1f}MB/s", flush=True)

    # marker object so the box knows the part count + total size
    import hashlib
    s3.put_object(Bucket=BUCKET, Key=f"{key}.manifest",
                  Body=f"{nparts}\n{total}\n".encode())
    print(f"DONE: {nparts} parts, {total} bytes in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
