"""Download only the POQ logs that accompany the existing verified TIM/POA selection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from human_acquisition_inputs import fetch, verify

LOCK = {"optical.md": "dc5ad1757084f27f452a9943f627740ec6e4d6237ae925095b94799b9d5a3f79",
        "quaternions.json": "73a4ea5f0bf3425b724d03735eb3e949e8d31a6e3c3e90aafc0e9417229a66d3"}


def companion(out, raw, *, download=False):
    for key, h in LOCK.items():
        if sha256((out/key).read_bytes()).hexdigest() != h:
            raise ValueError("Optical follow-up changed")
    hashes = {}
    for k, (url, n, md) in json.loads((out/"quaternions.json").read_text()).items():
        hashes[k] = fetch(raw/k, url, n, md) if download else verify(raw/k, n, md)
    return hashes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("raw", type=Path)
    args = p.parse_args()
    print(len(companion(args.out, args.raw, download=True)))
