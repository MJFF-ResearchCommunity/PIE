"""Replay the original SRPBS bootstrap to attribute invalid predictions.

This diagnostic never rejects a scanner, changes an estimate or returns
participant rows. Counts weight each held-out appearance by its multiplicity,
and each unique bootstrap pattern by its original frequency.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from external_travellers import panel, FEATURES, K, study
from pie.imaging.harmonize import combat, combat_apply
from pie.imaging.combat_diagnostics import combat_terms

DIGEST = "18c0f0c6780b4e9db9471d43fec5ab20a2ca9b02f98a7a37cc761f211b8b4eff"


def _init(path):
    global groups
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != DIGEST:
        raise ValueError("Expected the locked SRPBS v3 table")
    from io import BytesIO
    frame = panel(pd.read_csv(BytesIO(content), dtype={"sub": str, "scanner": str}), False)
    if not ((frame[FEATURES] > 0).all().all() and frame.qc_pass.eq(1).all()):
        raise ValueError("Incomplete features or QC")
    groups = [g for _, g in frame.groupby("sub", sort=True)]


def _replay(args):
    weights, copies = args
    distinct = int(np.count_nonzero(weights))
    c = Counter()
    if distinct < 3:
        return {"insufficient_people": int(copies)}
    affected = False
    for i in np.flatnonzero(weights):
        train = pd.concat([g for j, g in enumerate(groups) if j != i
                           for _ in range(weights[j])], ignore_index=True)
        test = groups[i]
        cov = [x for x in study.COVARS if train[x].nunique() > 1]
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            _, model = combat(train, FEATURES, "scanner", cov, nonlinear=())
            raw = combat_apply(model, test)[K].to_numpy()
            terms = combat_terms(model, test)
        cols = [FEATURES.index(f) for f in K]
        np.testing.assert_allclose(raw, terms.adjusted[:, cols], rtol=1e-9, atol=1e-7)
        bad = (~np.isfinite(raw)) | (raw <= 0)
        shifted = terms.after_location[:, cols]
        mult = terms.multiplier[:, cols]
        center = terms.center[:, cols]
        outside = np.zeros((len(test), 1), dtype=bool)
        for name in study.COVARS:
            x = test[name].to_numpy()
            outside[:, 0] |= (x < train[name].min()) | (x > train[name].max())
        count = int(weights[i])
        c["predictions"] += count * raw.size
        c["invalid"] += count * int(bad.sum())
        c["nonfinite"] += count * int((~np.isfinite(raw)).sum())
        c["zero"] += count * int((raw == 0).sum())
        c["negative"] += count * int((raw < 0).sum())
        c["extrapolated"] += count * int(outside.sum()) * len(cols)
        c["invalid_extrapolated"] += count * int((outside & bad).sum())
        c["invalid_positive_shifted"] += count * int(((shifted > 0) & bad).sum())
        c["invalid_nonpositive_center"] += count * int(((center <= 0) & bad).sum())
        c["invalid_amplified"] += count * int(((mult > 1) & bad).sum())
        c["invalid_ventricles"] += count * int(bad[:, [j for j,f in enumerate(K) if "Ventricle" in f]].sum())
        c["all_nonpositive_shifted"] += count * int((shifted <= 0).sum())
        if bad.any():
            affected = True
    c["invalid_draws" if affected else "valid_draws"] += 1
    return {k: int(v * copies) for k, v in c.items()}


def replay(path, jobs=1):
    weights = np.random.default_rng(20261218).multinomial(9, np.ones(9)/9, size=10000)
    patterns, counts = np.unique(weights, axis=0, return_counts=True)
    result = Counter()
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(path,)) as pool:
        for item in pool.map(_replay, zip(patterns, counts), chunksize=12):
            result.update(item)
    return dict(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    print(json.dumps(replay(args.table, args.jobs), indent=2))
