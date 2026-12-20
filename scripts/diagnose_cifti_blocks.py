"""Test a fixed four-frame dot-product remainder on paired released tables."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.cifti_correlation import aligned_cifti, cifti_pearson, compare_edges, _fisher, _upper
from validate_cifti_correlation import load_manifest, verified, summarize, N

TASK = {"leadtask": "e01480671f8fc0f7e8bfc6dc4acbe6d7e49a272bce69a8b7d4949d0bd006db8f",
        "multitask": "911171f61d695b9ddff1612f4ca25bada2e9ec2603797fd2f09523236d767eae"}
RUNS = dict(N, leadtask=44, multitask=15)


def inputs(base, study):
    if study not in TASK:
        return load_manifest(base, study)
    data = (base / f"manifest-{study}.json").read_bytes()
    if sha256(data).hexdigest() != TASK[study]:
        raise ValueError("Changed task inventory")
    return json.loads(data)


def diagnostic(signals, expected):
    checks, failures, details = {}, {}, []
    ref = _upper(expected)
    for name in ("promoted", "block4"):
        actual = cifti_pearson(signals, products=name)
        checks[name] = compare_edges(actual, expected)
        pred = _upper(actual)
        delta = np.abs(_fisher(pred) - _fisher(ref))
        bad = delta > 1e-6
        failures[name] = bad
        for a, b, d in zip(pred[bad], ref[bad], delta[bad]):
            ulp = float(np.spacing(np.float32(abs(b))))
            details.append(dict(method=name, abs_r=float(abs(b)), error_z=float(d),
                                ulps=float(abs(a - b) / ulp), remainder=len(signals) % 4))
    extra = failures["block4"] & ~failures["promoted"]
    fixed = failures["promoted"] & ~failures["block4"]
    return checks, details, int(extra.sum()), int(fixed.sum())


def assess(original, work, study):
    base = original if study == "rest" else work
    manifest = inputs(base, study)
    multi = study.startswith("multi")
    tables = load_manifest(work if multi else original, "multi" if multi else "rest")
    report = dict(passed=True, atlases={})
    for size in (156, 456):
        atlas = f"4S{size}Parcels"
        table, = [k for k in tables if atlas in k and k.endswith("dseg.tsv")]
        label = verified(work if multi else original, table, tables)
        keys = [k for k in manifest if atlas in k and k.endswith("timeseries.tsv")]
        if len(keys) != RUNS[study]:
            raise ValueError("Incomplete panel")
        checks, failures, details = [], Counter(), []
        extra = fixed = 0
        for k in sorted(keys):
            ref = k.replace("mean_timeseries", "pearsoncorrelation_relmat")
            try:
                signals, expected, _ = aligned_cifti(verified(base, k, manifest),
                                                     verified(base, ref, manifest), label)
                if signals.shape[1] != size:
                    raise ValueError("Incorrect atlas")
                stats, errors, new, removed = diagnostic(signals, expected)
            except (ValueError, KeyError, FileNotFoundError) as exc:
                failures[type(exc).__name__] += 1
                continue
            checks.append(stats)
            details.extend(errors)
            extra += new
            fixed += removed
        row = {name: summarize(checks, name) for name in ("promoted", "block4")}
        row.update(planned=len(keys), issues=dict(failures), errors=details, new=extra, resolved=fixed,
                   gained=sum(x["block4"]["passed"] and not x["promoted"]["passed"] for x in checks),
                   lost=sum(x["promoted"]["passed"] and not x["block4"]["passed"] for x in checks))
        report["atlases"][atlas] = row
        report["passed"] &= row["block4"]["passed"] == len(keys)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    seal(args.work / "blocks.json", {s: assess(args.original, args.work, s) for s in RUNS})
