"""Repeat measurements with explicit retained durations or additional FD thresholds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import pandas as pd

from collect_icv_repeats import seal
from pie.imaging.rest_audit import _table
from pie.imaging.retained_connectivity import (
    cortical_series, motion_indices, paired_reliability, retained_rows, window_features,
)
from retained_inputs import checked, manifest

MINUTES = (6, 12, 20)
TR = 2.2


def atlas_inputs(root):
    items = manifest(root, "msc")
    table, = [k for k in items if k.endswith("dseg.tsv")]
    image, = [k for k in items if k.endswith("dlabel.nii")]
    meta = pd.read_table(checked(root, items, table)).sort_values("index")
    cortex = meta[meta.network_label.notna()]
    if (len(cortex) != 200 or cortex.network_label.nunique() != 7
            or not cortex.label.is_unique or not cortex["index"].is_unique):
        raise ValueError("Unrecognized cortical atlas")
    path = checked(root, items, image)
    lut = nib.load(path).header.get_axis(0).label[0]
    if any(lut[i][0] != label for i, label in zip(cortex["index"], cortex.label_7network)):
        raise ValueError("Atlas name and index mismatch")
    return cortex, path


def success(result, arm, change, required):
    metric = result["metrics"]
    return bool(result["pairs"] == 28 and result["valid_draws"] >= 9500
                and result["n"] >= required and metric[arm]["median"] >= .40
                and metric[change]["ci"][0] > 0)


def reduce_session(job):
    root, source, mask, atlas, indices, networks, workbench = job
    with TemporaryDirectory(dir=root) as folder:
        converted = Path(folder) / "dense.dtseries.nii"
        subprocess.run([str(workbench), "-file-convert", "-cifti-version-convert",
                        str(source), "2", str(converted)], capture_output=True, check=True, timeout=300)
        dense = nib.load(converted)
        axis = dense.header.get_axis(0)
        if axis.unit != "SECOND" or not np.isclose(axis.step, TR):
            raise ValueError("Unexpected sampling interval")
        series, count = cortical_series(dense, nib.load(atlas), indices)
        retained = retained_rows(series, mask)
        features = [window_features(retained, networks, tr=TR, minutes=m) for m in MINUTES]
    return np.stack(features), int(count.min())


def duration(root, wb, jobs):
    meta, atlas = atlas_inputs(root)
    items = manifest(root, "msc")
    eligible, counts, seen = {}, [], set()
    for key in sorted(items):
        if not key.endswith("dtseries.nii"):
            continue
        subject, visit = re.search(r"/(sub-MSC\d+)/processed_restingstate_timecourses/ses-func(\d+)/",
                                   key).groups()
        if (subject, visit) in seen:
            raise ValueError("Duplicate acquisition")
        seen.add((subject, visit))
        source = checked(root, items, key)
        mask = np.loadtxt(checked(root, items, key.replace(".dtseries.nii", "_tmask.txt")))
        if mask.shape != (818,) or not np.isin(mask, (0, 1)).all():
            raise ValueError("Invalid release mask")
        counts.append(int(mask.sum()))
        if mask.sum() >= np.ceil(max(MINUTES) * 60 / TR):
            eligible.setdefault(subject, []).append((int(visit), source, mask))
    if len(seen) != 100 or len({s for s, _ in seen}) != 10:
        raise ValueError("Incomplete inventory")
    use = [entry for s in sorted(eligible) if len(eligible[s]) >= 4
           for entry in sorted(eligible[s])[:4]]
    tasks = [(root, path, mask, atlas, meta["index"].to_numpy(),
              meta.network_label.tolist(), wb) for _, path, mask in use]
    result = dict(sessions=len(seen), people=10, eligible_sessions=sum(map(len, eligible.values())),
                  selected=len(use), people_included=len(use)//4, frames=[int(np.ceil(m*60/TR)) for m in MINUTES],
                  retained_minutes=np.percentile(np.asarray(counts)*TR/60, [0, 25, 50, 75, 100]).tolist(),
                  retained_fraction=float(sum(counts)/(818*len(counts))), passed=False)
    if len(use) < 8:
        return result
    with ProcessPoolExecutor(jobs) as pool:
        records = list(pool.map(reduce_session, tasks))
    array = np.stack([r[0] for r in records]).reshape(-1, 4, 3, 28)
    arms = {str(m): array[:, :, i] for i, m in enumerate(MINUTES)}
    primary = paired_reliability(arms, [("20", "6")])
    pairs = {k: data.reshape(-1, 2, 2, 28).mean(2) for k, data in arms.items()}
    result.update(primary=primary, averaged=paired_reliability(pairs, [("20", "6")]),
                  minimum_vertices=min(r[1] for r in records),
                  passed=success(primary, "20", "20-6", 6))
    return result


def fd_panel(root, study):
    meta, _ = atlas_inputs(root)
    items = manifest(root, study)
    rows = {}
    for k in sorted(items):
        if not k.endswith("_motion.tsv"):
            continue
        s, v, r = re.search(r"/(sub-\d+)/ses-(\d+)/func/.*_run-(\d+)_", k).groups()
        idx = (s, int(v), int(r))
        if idx in rows:
            raise ValueError("Duplicate frame trace")
        motion = checked(root, items, k)
        info = json.loads(checked(root, items, k[:-3]+"json").read_text())
        if info["framewise_displacement"]["Units"] != "mm":
            raise ValueError("Unknown displacement units")
        ts = k.replace("motion.tsv", "space-fsLR_seg-4S256Parcels_stat-mean_timeseries.tsv")
        rows[idx] = (motion, checked(root, items, ts))
    rng = np.random.default_rng(20261220)
    planned, used, frames = 0, [], []
    for subject in sorted({key[0] for key in rows}):
        visits = sorted({v for s, v, r in rows if s == subject and
                         (s, v, 1) in rows and (s, v, 2) in rows})
        if len(visits) < 2:
            continue
        planned += 1
        scans = []
        for visit in visits[:2]:
            for run in (1, 2):
                trace, data = rows[subject, visit, run]
                fd = pd.read_table(trace, usecols=["framewise_displacement"]).to_numpy().ravel()
                signals = _table(data, precision="round_trip").loc[:, meta.label].to_numpy(float)
                choices = motion_indices(fd, len(signals), rng)
                scans.append((signals, choices))
                frames.append([len(fd), len(choices[0]), len(choices[1])])
        if any(len(c[1]) < max(100, .5 * len(x)) for x, c in scans):
            continue
        used.append([[window_features(x[indices], meta.network_label.tolist())
                      for indices in choices] for x, choices in scans])
    if (len(rows), planned) != {"fdlead": (87, 14), "fdmulti": (34, 7)}[study]:
        raise ValueError("Changed cohort")
    result = dict(planned=planned, complete=len(used), total_observed_kept=np.sum(frames, axis=0).tolist(),
                  runs_below_minimum=sum(k < max(100, .5*n) for n, _, k in frames), passed=False)
    if len(used) >= 2:
        values = np.stack(used).reshape(-1, 2, 2, 3, 28).mean(axis=2)
        panels = {k: values[:, :, i] for i, k in enumerate(("observed", "censored", "random"))}
        stats = paired_reliability(panels, [("censored", "observed"), ("censored", "random")])
        result.update(primary=stats, passed=success(stats, "censored", "censored-observed",
                                                  max(6, .80*planned)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("experiment", choices=["duration", "fd"])
    parser.add_argument("--wb", type=Path)
    parser.add_argument("--jobs", default=2, type=int)
    args = parser.parse_args()
    if args.experiment == "duration":
        if args.wb is None:
            parser.error("Use --wb for CIFTI-1 conversion")
        seal(args.root / "duration.json", duration(args.root, args.wb, args.jobs))
    else:
        seal(args.root / "fd.json", {k: fd_panel(args.root, k) for k in ("fdlead", "fdmulti")})
