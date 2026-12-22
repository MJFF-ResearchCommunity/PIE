"""Recover the trace of the original later-visit rigid fits, with integrity checks."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.diffusion_trace import recover_motion
from prepare_later_dwi import roster
from prepare_paired_dwi import signature
from replication_inputs import tag

PLANS = {"plan.md": "a910e48071dbc27e909f76cbff140bdecb8534b5dd2f6ca88f91a39778f9c52b",
         "repeats.md": "3660c503c9096e81e08a8b2a26d2a8f9e9fae8b83075b91d81edb98d26f51026"}
RIGID = "4d5d7e4bc2545e8a432823e4c4afd077cb962477fa860329e445c7937481e76a"


def verify_plan(out):
    for name, digest in PLANS.items():
        if signature(out / name) != digest:
            raise ValueError("Coordinate study registration differs")


def read_locked(path, digest):
    if signature(path) != digest:
        raise ValueError("Locked input differs")
    return json.loads(path.read_bytes())


def later_files(root, baseline):
    files, visits, _ = roster(baseline)
    summaries = read_locked(root / "later_rigid.json", RIGID)
    if len(summaries) != 14 or len(visits) != 14:
        raise ValueError("Unexpected later panel")
    for i, (group, checksum) in enumerate(zip(visits, summaries, strict=True)):
        path = root / group[0]
        folder = root / "rigid" / str(i)
        record = read_locked(folder / "record.json", checksum)
        for ext in (".json", ".bval", ".bvec"):
            f = path.with_suffix(ext)
            size, etag = files[f.relative_to(root).as_posix()]
            if f.stat().st_size != size or tag(f.read_bytes(), "-" in etag) != etag:
                raise ValueError("Later sidecar changed")
        if (signature(path) != record["inputs"]["source"]
                or signature(folder / "directions.txt") != record["vectors"]):
            raise ValueError("Original scan or rotated directions changed")
        yield path, folder, record


def run(out, later, baseline):
    verify_plan(out)
    target = out / "traces"
    target.mkdir(exist_ok=True)
    hashes = []
    for i, (p, folder, info) in enumerate(later_files(later, baseline)):
        print("Reconstructing visit", i+1, flush=True)
        b = np.loadtxt(p.with_suffix(".bval"))
        g = np.loadtxt(p.with_suffix(".bvec"))
        idx = np.flatnonzero(b != 250)
        saved = np.loadtxt(folder / "directions.txt")
        if len(idx) != 97 or g.shape != (3, 103):
            raise ValueError("Unexpected raw schedule")
        frames, delta = recover_motion(
            nib.load(p), idx, b[idx], g[:, idx], saved, mean_translation=info["mean_translation"],
            max_rotation=info["max_rotation"],
            progress=lambda n: print("Checked", n, flush=True) if n % 32 == 0 else None)
        f = target / f"motion_{i}.json"
        seal(f, dict(source=info["inputs"]["source"], indices=idx.tolist(), error=delta,
                     frames=[asdict(r) for r in frames]))
        hashes.append(signature(f))
    seal(out / "trace_manifest.json", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "later", "baseline"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
