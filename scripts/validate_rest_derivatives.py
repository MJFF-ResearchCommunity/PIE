"""Independent resting-state parcel reconstruction and repeat audit for ds007637."""
from argparse import ArgumentParser
from hashlib import md5, sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from analyse_fmri_validation import _icc31
from collect_icv_repeats import seal
from pie.imaging.rest_audit import check_parcels, paired_patterns

MANIFEST = "195901555534d2a3c37b4e02f564b7ae2db713a70b04af3a9d26539c4b4aae5a"


def repeats(rows):
    subjects = sorted({k[0] for k in rows})
    complete = [s for s in subjects if all((s, v, r) in rows for v in (1, 2) for r in (1, 2))]
    if len(complete) != 6:
        raise ValueError("Unexpected repeat panel")
    x, features = [], []
    for visit in (1, 2):
        pairs = [[rows[s, visit, run] for run in (1, 2)] for s in complete]
        x.append(np.array([np.mean([item[0] for item in p], axis=0) for p in pairs]))
        features.append(pd.DataFrame([pd.DataFrame([item[1] for item in p]).mean(skipna=False)
                                      for p in pairs]).sort_index(axis=1).to_numpy())
    ok = np.isfinite(features).all(axis=(0, 1))
    icc = _icc31(*(a[:, ok] for a in features))
    return dict(paired_patterns(*x), median_icc=float(np.nanmedian(icc)),
                estimable=int(np.isfinite(icc).sum()), complete_features=int(ok.sum()))


def run(root):
    raw = (root / "manifest-rest.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Manifest changed")
    keys = json.loads(raw)
    for k, (size, tag) in keys.items():
        path = root / k
        if path.stat().st_size != size or md5(path.read_bytes()).hexdigest() != tag:
            raise ValueError("Unverified derivative")
    summary, panels = {}, {}
    for size in (156, 456):
        atlas = f"4S{size}Parcels"
        table, = [k for k in keys if atlas in k and k.endswith("dseg.tsv")]
        rows, checks = {}, []
        for k in keys:
            if atlas not in k or not k.endswith("timeseries.tsv"):
                continue
            s, v, r = re.search(r"/(sub-\d+)/ses-(\d+)/func/.*_run-(\d+)_", k).groups()
            ref = k.replace("mean_timeseries", "pearsoncorrelation_relmat")
            key = s, int(v), int(r)
            if key in rows or ref not in keys:
                raise ValueError("Unmatched or repeated observation")
            check, edges, networks = check_parcels(root / k, root / ref, root / table)
            if check["parcels"] != size:
                raise ValueError("Wrong atlas size")
            checks.append(check)
            rows[key] = (edges, networks)
        errors = [c["maximum"] for c in checks if c["maximum"] is not None]
        summary[atlas] = dict(planned=28, verified=sum(c["passed"] for c in checks),
                              edges=sum(c["compared"] for c in checks),
                              masks=sum(c["mask_equal"] for c in checks),
                              maximum=max(errors, default=None))
        panels[atlas] = rows
    if all(item["verified"] == 28 for item in summary.values()):
        for atlas, rows in panels.items():
            summary[atlas]["repeat"] = repeats(rows)
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    base = parser.parse_args().root
    seal(base / "rest-results.json", run(base))
