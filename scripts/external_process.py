"""Process fixed CC0 panel. Deliberately does not read the outcomes."""
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from pie.imaging import fastsurfer as fs

DIGEST = "707eb25ef706dba51dfe196a86969c68e43aaba2460bad258cbd23bd4344a4c1"


def log(*a):
    print(dt.datetime.now().astimezone().isoformat(timespec="seconds"), *a, flush=True)


def process(folder):
    data = (folder / "selection.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Panel differs from registration")
    tags = sorted(row["tag"] for row in json.loads(data))
    sd = folder / "fs"
    scans = folder / "scans"
    errors, todo, results = [], [], []
    log("begin", len(tags))
    for tag in tags:
        try:
            for kind in (["T1w", "FLAIR"] if tag.startswith("F") else ["T1w"]):
                img = nib.load(scans / f"{tag}_{kind}.nii.gz")
                if img.ndim != 3 or img.header.get_xyzt_units()[0] != "mm" or not (
                        np.isfinite(img.affine).all() and abs(np.linalg.det(img.affine[:3, :3])) > 0):
                    raise ValueError((tag, kind, img.shape, img.header.get_xyzt_units()))
            todo.append(tag)
        except Exception:
            traceback.print_exc()
            errors.append(tag)

    def flair(tag):
        out = folder / "masks" / tag
        if (out / "summary.json").is_file():
            return
        log("FLAIR start", tag)
        with (folder / f"{tag}.log").open("a") as record:
            subprocess.run([sys.executable, str(Path(__file__).with_name("apply_wmh_boundary.py")),
                            "--flair", scans / f"{tag}_FLAIR.nii.gz", "--fastsurfer", sd / tag,
                            "--out", out], env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                           stdout=record, stderr=subprocess.STDOUT, check=True, timeout=1800)
        log("FLAIR done", tag)

    def stats(tag):
        if not fs.complete_segmentation(sd, tag):
            raise RuntimeError(tag)
        fs.finish_stats(sd, tag, threads=3)
        log("T1 done", tag)
        if tag.startswith("F"):
            results.append((tag, wm.submit(flair, tag)))

    with ThreadPoolExecutor(2) as wm, ThreadPoolExecutor(2) as cpu:
        for i in range(0, len(todo), 4):
            cases = todo[i:i + 4]
            log("batch", cases)
            fs.segment_batch([scans / f"{t}_T1w.nii.gz" for t in cases], sd)
            for tag in cases:
                if not (sd / tag / fs.SEG_FILE).exists():
                    log("batch missing, single fallback", tag)
                    try:
                        fs.segment(scans / f"{tag}_T1w.nii.gz", sd, tag)
                    except Exception:
                        traceback.print_exc()
                        errors.append(tag)
                        continue
                results.append((tag, cpu.submit(stats, tag)))
    for tag, job in results:
        try:
            job.result()
        except Exception:
            traceback.print_exc()
            errors.append(tag)
    log("end, errors", errors)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(process(Path(sys.argv[1]).resolve()))
