"""Two independent, as-delivered diffusion studies. Never supplies a clinical prediction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import zlib
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import requests

from collect_icv_repeats import seal
from external_imaging_inputs import inputs, CHECK, fingerprint
from pie.imaging.atlases import TEMPLATEFLOW
from pie.imaging.diffusion_repeats import check_gradients, posterior_freewater

PIN = {"T2w": "fa2c4a3a62384cd20a9cfc280dacaf8d7feec6eeaf87295cda25e9521f232a37",
       "desc-brain_mask": "b9c0c51465ed3a8aac2878923ca3fde123d100ee1e4ac05d127f5e16803722b2"}


def templates(root):
    for label, digest in PIN.items():
        path = root / (label + ".nii.gz")
        if not path.exists():
            r = requests.get(TEMPLATEFLOW + "tpl-MNI152NLin2009cAsym_res-02_" + path.name, timeout=90)
            r.raise_for_status()
            path.write_bytes(r.content)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed anatomical template")


def antwerp(root):
    archive = root / "BQMinded_data.zip"
    if fingerprint(archive) != CHECK:
        raise ValueError("Archive mismatch")
    selected = re.compile(r"BQMinded_data/Subject[0-9]+/(Prisma|Skyra)/"
                          r"(DKI[12]_(PA\.(nii\.gz|json|bval|bvec)|b0_AP\.(nii\.gz|json))|"
                          r"T1_(defaced\.(nii\.gz|json)|BrainMask\.nii\.gz))")
    with ZipFile(archive) as z:
        names = [n for n in z.namelist() if selected.fullmatch(n)]
        if len(set(names)) != 38 * 2 * 15 or len(names) != len(set(names)):
            raise ValueError("Archive selection mismatch")
        for n in names:
            path = root / n
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.exists():
                crc = 0
                with path.open("rb") as existing:
                    while block := existing.read(1 << 20):
                        crc = zlib.crc32(block, crc)
                if path.stat().st_size != z.getinfo(n).file_size or crc != z.getinfo(n).CRC:
                    raise ValueError("Existing input differs from verified archive")
                continue
            # Read to EOF to check CRC even on restart.
            with z.open(n) as src, path.with_suffix(".part").open("wb") as dest:
                shutil.copyfileobj(src, dest, length=1 << 20)
            path.with_suffix(".part").replace(path)
    data = {}
    for p in sorted((root / "BQMinded_data").glob("Subject*/*/DKI[12]_PA.bval")):
        key = p.parents[1].name, p.parent.name + p.name[3]
        data[key] = p.with_suffix("")
    return data


def valladolid(root):
    data = {}
    for name, (size, checksum) in inputs(root, "ds008695").items():
        p = root / name
        if p.stat().st_size != size or fingerprint(p) != checksum:
            raise ValueError("Changed acquisition")
        if name.endswith("AP_dwi.bval"):
            data[p.parents[2].name, p.parents[1].name] = p.with_suffix("")
    return data


def gradients(prefix):
    return np.loadtxt(prefix.with_suffix(".bval")), np.loadtxt(prefix.with_suffix(".bvec"))


def verify(data, study):
    people = {s for s, _ in data}
    v = study == "valladolid"
    runs = ["ses-0" + str(i) for i in range(1, 5)] if v else ["Prisma1", "Prisma2", "Skyra1", "Skyra2"]
    if len(people) != (11 if v else 38) or set(data) != {(s, r) for s in people for r in runs}:
        raise ValueError("Incomplete acquisition panel")
    for p in data.values():
        img = nib.load(p.with_suffix(".nii.gz"))
        b, _ = check_gradients(img.shape, *gradients(p))
        if v:
            rev = p.with_name(p.name.replace("AP_dwi", "PA_dwi"))
            other = nib.load(rev.with_suffix(".nii.gz"))
            a, c = [json.loads(x.with_suffix(".json").read_text()) for x in (p, rev)]
            if (img.shape[:3] != other.shape or not np.allclose(img.affine, other.affine)
                    or (a["PhaseEncodingDirection"], c["PhaseEncodingDirection"]) != ("j-", "j")
                    or not all(0 < m["TotalReadoutTime"] < 1 for m in (a, c))
                    or not all(np.all(g == 0) for g in gradients(rev))):
                raise ValueError("Reverse reference mismatch")
        elif not np.array_equal(np.sort(b), np.repeat([0, 700, 1200, 2800], [6, 25, 45, 75])):
            raise ValueError("Unexpected DKI gradient design")


@contextmanager
def uncompressed(root, p):
    """Use an uncompressed proxy for repeated sparse reads on large runs."""
    with TemporaryDirectory(dir=root) as tmp:
        raw = Path(tmp) / "data.nii"
        with gzip.open(p.with_suffix(".nii.gz")) as src, raw.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        yield nib.load(raw)


def measure(item):
    root, p, mode = item
    with uncompressed(root, p) as image:
        return posterior_freewater(image, *gradients(p), pooling=mode == "pooled",
                                   constrained=mode == "constrained",
                                   template=nib.load(root / "T2w.nii.gz"),
                                   template_mask=nib.load(root / "desc-brain_mask.nii.gz"))


def run(root, study, jobs, mode="original"):
    templates(root)
    data = (valladolid if study == "valladolid" else antwerp)(root)
    verify(data, study)
    print("Verified", len(data), flush=True)
    output = {}
    with ProcessPoolExecutor(jobs) as pool:
        for i, (key, row) in enumerate(zip(data, pool.map(measure, [(root, p, mode) for p in data.values()]))):
            output.setdefault(key[0], {})[key[1]] = row
            print(i+1, "/", len(data), flush=True)
    seal(root / (study + ("" if mode == "original" else "-" + mode) + "-measurements.json"), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=["valladolid", "antwerp"])
    parser.add_argument("--jobs", type=int, default=3)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--pooling", dest="mode", action="store_const", const="pooled")
    methods.add_argument("--constrained", dest="mode", action="store_const", const="constrained")
    parser.set_defaults(mode="original")
    args = parser.parse_args()
    run(args.root, args.study, args.jobs, args.mode)
