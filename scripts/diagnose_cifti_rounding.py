"""Evaluate an alignment hypothesis without selecting a new feature calculation."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from collect_icv_repeats import seal
from pie.imaging.cifti_correlation import _upper, cifti_pearson
from pie.imaging.cifti_rounding import prefix_consistency, vector_correlations
from pie.imaging.connectivity_repeats import read_parcels
from validate_cifti_correlation import load_manifest, verified
from validate_native_connectivity import inventory, outside

PIN = "75262d4c14dd0159413a5c1d8b60479225e86c070b31ff9737364d6ebe86ae3d"


def diagnostic(root, table_root, manifest, tables, dataset, n):
    atlas = f"4S{n}Parcels"
    table, = [k for k in tables if atlas in k and k.endswith("dseg.tsv")]
    meta = pd.read_table(verified(table_root, table, tables)).sort_values("index")
    cases = [k for k in manifest if atlas in k and k.startswith(dataset + "/")
             and k.endswith("ptseries.nii")]
    if len(cases) != {"ds006779": 87, "ds007637": 34}[dataset]:
        raise ValueError("Unexpected sample")
    counts = Counter()
    for key in cases:
        ref = key.replace("mean_timeseries.ptseries", "pearsoncorrelation_boldmap.pconn")
        series = read_parcels(verified(root, key, manifest), meta, series=True)
        expected = read_parcels(verified(root, ref, manifest), meta)
        zero, four = vector_correlations(series)
        info = prefix_consistency(zero, four, expected)
        counts.update(info)
        known = outside(cifti_pearson(series, products="promoted"), expected)
        counts.update(promoted_outside=int(known.sum()),
                      zero_covers_outside=int(np.sum(known & (_upper(zero) == _upper(expected)))),
                      four_covers_outside=int(np.sum(known & (_upper(four) == _upper(expected)))))
    return dict(counts, planned=len(cases), passed=counts["compatible"] == len(cases))


def assess(root, previous):
    raw = (root / "manifest-prefix.json").read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Changed 4S356 inventory")
    new = json.loads(raw)
    results = {}
    for study, series in (("lead", "ds006779"), ("multi", "ds007637")):
        results[study] = {"356": diagnostic(root, root, new, new, series, 356)}
        print(study, "new complete", flush=True)
        for n in (156, 456):
            results[study][str(n)] = diagnostic(root, previous, inventory(root, study),
                                                load_manifest(previous, "multi"), series, n)
            print(study, n, "complete", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    seal(args.root / "rounding.json", assess(args.root, args.previous))
