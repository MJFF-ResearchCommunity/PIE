"""Compare a reference-independent eight-frame product path on binary inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from alignment_inputs import EXPECTED
from collect_icv_repeats import seal
from pie.imaging.cifti_correlation import compare_edges, cifti_pearson
from pie.imaging.cifti_rounding import eight_frame_pearson
from pie.imaging.connectivity_repeats import read_parcels
from validate_cifti_correlation import load_manifest, verified, summarize
from validate_native_connectivity import outside


def one(job):
    source, target, table = job
    meta = pd.read_table(table).sort_values("index")
    series = read_parcels(source, meta, series=True)
    classic = cifti_pearson(series, products="promoted")
    eight = eight_frame_pearson(series)
    reference = read_parcels(target, meta)
    a, b = outside(classic, reference), outside(eight, reference)
    return dict(promoted=compare_edges(classic, reference), eight=compare_edges(eight, reference),
                resolved=int((a & ~b).sum()), new=int((b & ~a).sum()))


def panel(root, previous, study, size, pool):
    atlas = f"4S{size}Parcels"
    key = {556: "eight", 356: "prefix"}.get(size, study)
    raw = (root / f"manifest-{key}.json").read_bytes()
    if sha256(raw).hexdigest() != EXPECTED[key]:
        raise ValueError("Unregistered panel")
    data = json.loads(raw)
    table, items = ((root, data) if size in (556, 356) else (previous, load_manifest(previous, "multi")))
    filename, = [k for k in items if atlas in k and k.endswith("dseg.tsv")]
    definition = verified(table, filename, items)
    prefix = {"lead": "ds006779/", "multi": "ds007637/"}[study]
    jobs = []
    for k in data:
        if k.startswith(prefix) and atlas in k and k.endswith("ptseries.nii"):
            ref = k.replace("mean_timeseries.ptseries", "pearsoncorrelation_boldmap.pconn")
            jobs.append((verified(root, k, data), verified(root, ref, data), definition))
    if len(jobs) != {"lead": 87, "multi": 34}[study]:
        raise ValueError("Changed panel")
    stats = list(pool.map(one, jobs))
    result = {name: summarize(stats, name) for name in ("promoted", "eight")}
    for name in ("resolved", "new"):
        result[name] = sum(r[name] for r in stats)
    print(study, size, result["eight"]["passed"], len(jobs), flush=True)
    return dict(result, planned=len(jobs), passed=result["eight"]["passed"] == len(jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as executor:
        result = {str(size): {s: panel(args.root, args.previous, s, size, executor)
                              for s in ("lead", "multi")} for size in (556, 156, 356, 456)}
    seal(args.root / "eight.json", result)
