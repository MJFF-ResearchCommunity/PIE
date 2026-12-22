"""Verify frozen signals and record visit-level scanner diagnostics before pairing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from extract_freewater_support import PANELS, original_visits
from freewater_scanner_inputs import SITES
from pie.imaging.freewater_scanners import relaxation_fraction, unavailable_reason, visit_diagnostics
from prepare_paired_dwi import SCANNERS, signature


def check_baseline(old, fit):
    full = fit["full"]
    if (old["valid"] != full["valid"] or old["total"] != full["total"]
            or old["reasons"] != fit["counts"]
            or (old["value"] is None) != (full["mean"] is None)
            or (old["value"] is not None and abs(old["value"] - full["mean"]) > 1e-6)):
        raise ValueError("Did not reproduce the original scanner reference")


def measure(item):
    path, digest, old = item
    if signature(path) != digest:
        raise ValueError("Changed visit")
    with np.load(path, allow_pickle=False) as a:
        te, tr = float(a["te"]), float(a["tr"])
        timing = dict(te_ms=1000 * te, tr_s=tr, sensitivity=100 * relaxation_fraction(te, tr))
        row = dict(key=a["key"].item(), digest=digest, placed=bool(a["placed"]), metrics=timing)
        if not row["placed"]:
            if old is not None:
                raise ValueError("Missing original visit")
            row["issue"] = unavailable_reason(a)
            return row
        b = a["b"]
        row.update(visit_diagnostics(a["signals"], b, a["v"], a["side"], a["counts"]))
        row["metrics"].update(timing, motion=float(a["motion"]), b0_count=int((b == 0).sum()))
        if old is not None:
            check_baseline(old["individual"], row["fits"]["dipy"])
    return row


def verify_order(rows, study):
    sites = SCANNERS if study == "original" else SITES
    people = set()
    if len(rows) != PANELS[study]:
        raise ValueError("Wrong number of visits")
    for first, second in zip(rows[::2], rows[1::2]):
        a, b = [row["key"].split("/")[1:3] for row in (first, second)]
        if a[0] != b[0] or a[0] in people or (a[1], b[1]) != sites:
            raise ValueError("Unexpected participants or scanner order")
        people.add(a[0])
    return people


def run(root, source, study, lock, jobs):
    path = root / f"signals-{study}.json"
    if signature(path) != lock:
        raise ValueError("Changed signal manifest")
    digests = json.loads(path.read_bytes())
    if len(digests) != PANELS[study] or len(set(digests)) != len(digests):
        raise ValueError("Unexpected signal records")
    old = original_visits(source) if study == "original" else [None] * PANELS[study]
    tasks = [(path.with_suffix("") / f"{j}.npz", d, old[j]) for j, d in enumerate(digests)]
    with ProcessPoolExecutor(jobs) as executor:
        visits = list(executor.map(measure, tasks))
    verify_order(visits, study)
    seal(root / f"measured-{study}.json", visits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("study", choices=tuple(PANELS))
    parser.add_argument("--lock", required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.source, args.study, args.lock, args.jobs)
