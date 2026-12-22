"""Measure frozen signal records, verifying original results before pairing people."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from collect_water_acquisition import LOCKS, prior
from pie.imaging.diffusion_repeats import freewater_summary
from pie.imaging.water_acquisition import acquisition_water
from prepare_paired_dwi import signature


def parity(row, reference):
    x, z = row["mean"], reference["mean"]
    if (any(row[k] != reference[k] for k in ("total", "valid"))
            or (x is None) != (z is None)
            or (x is not None and not np.isclose(x, z, atol=1.e-6, rtol=0))):
        raise ValueError("Previous counts or estimate did not reproduce")


def measurement(item):
    path, digest, study, old = item
    if signature(path) != digest:
        raise ValueError("Changed scan inputs")
    with np.load(path, allow_pickle=False) as a:
        if a["key"].item() != old["key"]:
            raise ValueError("Acquisitions reordered")
        if not a["placed"]:
            if a["issue"].item() != old["issue"]:
                raise ValueError("Changed exclusion")
            out = dict(placed=False, issue=old["issue"], fits={}, calibration={}, timing={},
                       heldout=None, extrapolation=None)
        else:
            data = a["y"], a["b"], a["v"], a["side"]
            if study == "antwerp":
                parity(freewater_summary(*data), old)
            out = acquisition_water(*data, a["references"], te=float(a["te"]), tr=float(a["tr"]))
            if study != "antwerp":
                baseline = old["fits"]["linear"]
                parity(out["fits"]["linear"], baseline["full"])
                if out["fits"]["linear"]["counts"] != baseline["counts"]:
                    raise ValueError("Changed fit exclusions")
    return dict(out, key=old["key"], digest=digest)


def run(root, source, study, lock, jobs):
    path = root / f"inputs-{study}.json"
    if signature(path) != lock:
        raise ValueError("Mismatched input lock")
    digests = json.loads(path.read_bytes())
    if len(set(digests)) != len(digests):
        raise ValueError("Repeated signal file")
    records = prior(source, study)
    tasks = [(root / study / f"{i}.npz", h, study, r)
             for i, (h, r) in enumerate(zip(digests, records, strict=True))]
    results = []
    with ProcessPoolExecutor(jobs) as executor:
        for i, result in enumerate(executor.map(measurement, tasks), 1):
            results.append(result)
            if i % 10 == 0:
                print("Verified and measured", i, flush=True)
    seal(root / f"visits-{study}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("study", choices=tuple(LOCKS))
    parser.add_argument("--lock", required=True)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.root, args.source, args.study, args.lock, args.jobs)
