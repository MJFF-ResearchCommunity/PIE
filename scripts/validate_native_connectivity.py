"""Direct Workbench reconstruction and paired 4S256 measurement experiment."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from collect_icv_repeats import seal
from pie.imaging.cifti_correlation import aligned_cifti, cifti_pearson, compare_edges, _fisher, _upper
from pie.imaging.connectivity_repeats import matched_networks, read_parcels, run_averaging
from validate_cifti_correlation import load_manifest, verified, summarize

PINS = {"lead": "b3b32b8a648ad73db1641d92a969c7b93013a49d4dd2c46b454e040b339de3d2",
        "multi": "d93fc8c9cebd04927a45b36747acb42f6c7bba8d4253198c52ccc25cd553c5ce",
        "network": "2e7627a18f64385a69be473ad6a7111c904f19e8bf4a71e2a3ca5413cc16edc5"}


def inventory(root, name):
    raw = (root / ("manifest-" + name + ".json")).read_bytes()
    if sha256(raw).hexdigest() != PINS[name]:
        raise ValueError("Unregistered binary panel")
    return json.loads(raw)


def outside(a, b):
    return np.abs(_fisher(_upper(a)) - _fisher(_upper(b))) > 1e-6


def compare_one(wb, source, published, ts, ref, atlas):
    text_series, text_ref, meta = aligned_cifti(ts, ref, atlas)
    series = read_parcels(source, meta, series=True)
    expected = read_parcels(published, meta)
    if (series.shape != text_series.shape or text_ref.shape != expected.shape
            or not np.array_equal(series, text_series, equal_nan=True)
            or not np.array_equal(expected, text_ref, equal_nan=True)):
        raise ValueError("Binary and text export differ")
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "test.pconn.nii"
        subprocess.run([str(wb), "-cifti-correlation", str(source), str(target)],
                       check=True, capture_output=True, timeout=180)
        actual = read_parcels(target, meta)
    promoted = cifti_pearson(series, products="promoted")
    single = cifti_pearson(series, products="single")
    a, b = outside(promoted, expected), outside(actual, expected)
    return dict(wb=compare_edges(actual, expected), pie=compare_edges(promoted, expected),
                single_vs_wb=compare_edges(single, actual),
                shared=int((a & b).sum()), resolved=int((a & ~b).sum()), new=int((~a & b).sum()))


def replay(root, previous, study, wb):
    data = inventory(root, study)
    text = load_manifest(previous, study)
    tables = load_manifest(previous, "multi")
    results = {}
    for n in (156, 456):
        atlas = f"4S{n}Parcels"
        label, = [k for k in tables if atlas in k and k.endswith("dseg.tsv")]
        cases = [k for k in data if atlas in k and k.endswith("ptseries.nii")]
        if len(cases) != {"multi": 34, "lead": 87}[study]:
            raise ValueError("Incomplete panel")
        rows, problems = [], Counter()
        for key in cases:
            pconn = key.replace("mean_timeseries.ptseries", "pearsoncorrelation_boldmap.pconn")
            ts = key.replace("_den-91k_", "_").replace(".ptseries.nii", ".tsv")
            ref = ts.replace("mean_timeseries", "pearsoncorrelation_relmat")
            try:
                rows.append(compare_one(wb, verified(root, key, data), verified(root, pconn, data),
                                        verified(previous, ts, text), verified(previous, ref, text),
                                        verified(previous, label, tables)))
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                problems[type(error).__name__] += 1
                if sum(problems.values()) == 1:
                    print(study, n, type(error).__name__, str(error)[:120], flush=True)
        counts = {k: sum(r[k] for r in rows) for k in ("shared", "resolved", "new")}
        stats = {k: summarize(rows, k) for k in ("wb", "pie", "single_vs_wb")}
        results[atlas] = dict(stats, **counts, planned=len(cases), matched_exports=len(rows),
                              errors=dict(problems))
        print(study, atlas, len(rows), "comparable", flush=True)
    return dict(atlases=results, **{name + "_passed": all(r[name]["passed"] == r["planned"]
                for r in results.values()) for name in ("wb", "pie")})


def network_panel(root, study):
    manifest = inventory(root, "network")
    label, = [k for k in manifest if k.endswith("dseg.tsv")]
    meta = pd.read_table(verified(root, label, manifest)).sort_values("index")
    cortical = meta["network_label"].notna().to_numpy()
    networks = meta.loc[cortical, "network_label"].tolist()
    if len(meta) != 256 or len(networks) != 200 or len(set(networks)) != 7:
        raise ValueError("Unexpected atlas")
    rows = {}
    for key in manifest:
        if not key.startswith(study + "/") or not key.endswith("pconn.nii"):
            continue
        s, v, r = re.search(r"/(sub-\d+)/ses-(\d+)/func/.*_run-(\d+)_", key).groups()
        index = (s, int(v), int(r))
        if index in rows:
            raise ValueError("Duplicate run")
        a = read_parcels(verified(root, key, manifest), meta)
        rows[index] = a[np.ix_(cortical, cortical)]
    block = []
    for s in sorted({p for p, v, r in rows}):
        visits = sorted({v for p, v, r in rows if p == s and
                         (s, v, 1) in rows and (s, v, 2) in rows})
        if len(visits) >= 2:
            block.append([[rows[s, v, r] for r in (1, 2)] for v in visits[:2]])
    expected = {"ds006779": (87, 14), "ds007637": (34, 7)}
    if (len(rows), len(block)) != expected[study]:
        raise ValueError("Changed matched cohort")
    panel, names, retained = matched_networks(block, networks)
    if len(names) != 28:
        raise ValueError("Incomplete network features")
    return dict(run_averaging(panel), common_edges=retained, labels=names, available_runs=len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=PINS)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--wb", type=Path)
    args = parser.parse_args()
    if args.study == "network":
        result = {k: network_panel(args.root, k) for k in ("ds006779", "ds007637")}
    else:
        if args.previous is None or args.wb is None:
            parser.error("Supply --previous and --wb for the binary study")
        version = subprocess.check_output([str(args.wb), "-version"], text=True)
        if "Version: 1.5.0" not in version.splitlines():
            parser.error("Expected Workbench 1.5.0")
        result = replay(args.root, args.previous, args.study, args.wb)
    seal(args.root / (args.study + "-native.json"), result)
