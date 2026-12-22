"""Verify study inputs and seal separate aggregate and private records."""
import hashlib
import json
from pathlib import Path

from collect_icv_repeats import seal
from human_acquisition_inputs import verify

LOCK = {"plan.md": "8d46d8131bdae655ab455eb99f31e9bc95cfa20628fbd81698f4a0a844a70c12",
        "registration.md": "cfa5a0af78565166f79e5c4661eb9debd68836ecb82a32552348e5fd205567b1",
        "inventory.json": "f39a50a9c7d677d8a3d109d6babee1d345bb33f081e6aa8aa94958da1ad08214"}


def study(out, raw, prefix):
    for key, digest in LOCK.items():
        if hashlib.sha256((out/key).read_bytes()).hexdigest() != digest:
            raise ValueError("Protocol or inventory changed")
    manifest = json.loads((out/"inventory.json").read_text())
    return {k: verify(raw/k, size, digest) for k, (_, size, digest) in manifest.items()
            if k.startswith(prefix)}


def save(out: Path, name, hashes, rows, summary):
    seal(out/(name+"_records.json"), dict(inputs=hashes, rows=rows))
    seal(out/(name+".json"), summary)
