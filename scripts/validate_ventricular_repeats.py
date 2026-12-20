"""Short-interval T1 variability study. Private measurements and aggregate results."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

import nibabel as nib

from collect_icv_repeats import seal
from external_imaging_inputs import inputs, fingerprint
from pie.imaging.ventricular_change import compare_regions, variability_contrast

FILES = {"standard/MNI152_T1_2mm.nii.gz": "0585cd056bf5ccfb8bf97a5f6a66082d4e7caad525718fc11e40d80a827fcb92",
         "atlases/HarvardOxford/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz":
             "72140df8117250d915b753ca2937e078c917525d206e6185e2c1b4ab703fbfcc"}


def measure(paths):
    import ants
    ants.config.set_ants_deterministic(seed_value=20261219)
    standard, atlas = [nib.load(Path(os.environ["FSLDIR"]) / "data" / f) for f in FILES]
    try:
        return compare_regions([nib.load(path) for path in paths], template=standard, atlas=atlas)
    except ValueError as error:
        return {"issue": str(error)}


def run(root, jobs):
    data = {}
    for f, expected in FILES.items():
        if sha256((Path(os.environ["FSLDIR"]) / "data" / f).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed atlas input")
    for name, (size, digest) in sorted(inputs(root, "ds008695").items()):
        if name.endswith("_T1w.nii.gz"):
            path = root / name
            if path.stat().st_size != size or fingerprint(path) != digest:
                raise ValueError("Changed T1 input")
            data.setdefault(path.parents[2].name, []).append(path)
    if len(data) != 11 or any([p.parents[1].name for p in paths] !=
                              ["ses-01", "ses-02", "ses-03", "ses-04"] for paths in data.values()):
        raise ValueError("Incomplete series")
    result = {}
    with ProcessPoolExecutor(jobs) as pool:
        for person, measures in zip(data, pool.map(measure, data.values())):
            result[person] = measures
            print(len(result), "/ 11", flush=True)
    seal(root / "ventricular-measurements.json", result)


def score(root, digest):
    raw = (root / "ventricular-measurements.json").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Changed ventricular measurements")
    rows = list(json.loads(raw).values())
    if len(rows) != 11:
        raise ValueError("Incomplete roster")
    ok = [r for r in rows if "issue" not in r]
    if any(len(r[k]) != 4 for r in ok for k in ("independent", "shared")):
        raise ValueError("Incomplete visits")
    out = dict(expected=11, complete=len(ok), lock=digest, passed=False)
    if len(ok) >= 2:
        out["contrast"] = variability_contrast(*[[r[k] for r in ok] for k in ("independent", "shared")])
        out["passed"] = len(ok) == 11 and out["contrast"]["reduced"]
    seal(root / "ventricular-results.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--digest")
    args = cli.parse_args()
    if args.digest:
        score(args.root, args.digest)
    else:
        run(args.root, args.jobs)
