"""Screen deliberate DWI motion using the public scanner-clock and pose logs."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from optical_pose_inputs import companion

from human_acquisition_inputs import COHORT
from human_acquisition_lock import save, study
from pie.imaging.dwi_pose import pose_summary, second_means, tracker_rotations


def clock(x):
    t = x.replace(":", "")
    h, m, s = int(t[:2]), int(t[2:4]), float(t[4:])
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
        raise ValueError("Invalid scanner time")
    return h*3600 + m*60 + s


def entries(path, marker):
    with path.open(encoding="latin1") as f:
        for line in f:
            if marker in line:
                break
        else:
            raise ValueError("Missing tracker header")
        for line in f:
            if line.strip():
                yield line.split()


def windows(base, ends, paths, *, paired=False):
    found = {key: [] for key in ends}
    for tim in paths:
        times = {}
        for fields in entries(tim, "Point Cloud Number"):
            idx, t = int(fields[0]), clock(fields[3])
            if any(end-43 <= t <= end+1 for end in ends.values()):
                if idx in times:
                    raise ValueError("Duplicate clock frame ID")
                times[idx] = t
        if not times:
            continue
        poa = tim.with_name(tim.name[:-7]+"POA.tsp")
        if poa not in base:
            raise ValueError("Missing verified pose file")
        trace = {}
        for fields in entries(poa, "Frame Number"):
            idx = int(fields[0])
            if idx in times:
                if idx in trace or len(fields) < 17:
                    raise ValueError("Invalid pose row")
                trace[idx] = np.array(fields[1:17], float).reshape(4, 4)
        quats = {}
        if paired:
            poq = tim.with_name(tim.name[:-7]+"POQ.tsp")
            if poq not in base:
                raise ValueError("Missing verified quaternion file")
            for fields in entries(poq, "Frame Number"):
                idx = int(fields[0])
                if idx in times:
                    if idx in quats or len(fields) < 5:
                        raise ValueError("Invalid quaternion row")
                    quats[idx] = np.array(fields[1:5], float)
        for key, end in ends.items():
            if min(times.values()) <= end-42 and max(times.values()) >= end:
                ids = [i for i in times if end-42 <= times[i] < end and i in trace]
                item = ([times[i] for i in ids], [trace[i] for i in ids])
                if paired:
                    qids = {i for i in times if end-42 <= times[i] < end and i in quats}
                    item += ([quats[i] for i in ids] if set(ids) == qids else [],)
                found[key].append(item)
    return found


def reduce_window(candidates, end, trim):
    if len(candidates) != 1:
        return dict(reason="clock coverage" if not candidates else "ambiguous clock")
    t, m = (np.asarray(q) for q in candidates[0][:2])
    keep = (t >= end-42+trim) & (t < end-trim)
    if not keep.any():
        return dict(reason="missing poses")
    t, m = t[keep], m[keep]
    if (not np.isfinite(m).all() or not np.allclose(m[:, 3], [0., 0., 0., 1.])
            or np.any(np.diff(t) > .5)):
        return dict(reason="invalid matrix or clock gap")
    try:
        directions = m[:, :3, :3]
        options = dict(start=end-42+trim, seconds=42-2*trim)
        extra = {}
        if len(candidates[0]) == 3:
            quat = np.asarray(candidates[0][2])
            if len(quat) != len(keep):
                return dict(reason="different frame IDs")
            projected, directions = tracker_rotations(directions, quat[keep])
            polar = second_means(t, projected, **options)
            extra.update(polar=pose_summary(polar), polar_means=polar.tolist())
        sec = second_means(t, directions, **options)
        result = pose_summary(sec)
        if extra:
            extra["difference"] = abs(extra["polar"]["span"]-result["span"])
            if extra["difference"] > .5:
                return dict(reason="span disagreement", **extra)
        return dict(reason=None, means=sec.tolist(), frames=len(t), **extra, **result)
    except ValueError as exc:
        return dict(reason=str(exc))


def summary(rows):
    report = {}
    for condition in ("pmcoff", "pmcon"):
        for trim in (0, 5):
            group = [r for r in rows if r["correction"] == condition and r["trim"] == trim]
            pairs = [r for r in group if not r["still"]["reason"] and not r["nod"]["reason"]]
            larger = sum(r["nod"]["span"] > r["still"]["span"] for r in pairs)
            out = dict(people=len(group), paired=len(pairs), larger=larger,
                       discrimination=len(pairs) >= 8 and larger >= .8*len(pairs))
            for run in ("still", "nod"):
                valid = [r[run] for r in group if r[run]["reason"] is None]
                spans = [v["span"] for v in valid]
                out[run] = dict(valid=len(valid), peaks=sum(v["peak"] for v in valid),
                                holds=sum(v["held"] for v in valid), maximum=max(spans, default=None),
                                median=float(np.median(spans)) if spans else None,
                                missing=dict(Counter(r[run]["reason"] for r in group if r[run]["reason"])))
                differences = [v["difference"] for v in valid if "difference" in v]
                if differences:
                    out[run].update(maximum_difference=max(differences),
                                    polar_peaks=sum(v["polar"]["peak"] for v in valid),
                                    polar_holds=sum(v["polar"]["held"] for v in valid))
            report[condition+"_"+str(42-2*trim)] = out
    return report


def run(out, raw, paired=False):
    hashes = study(out, raw, COHORT+"/")
    if paired:
        hashes.update(companion(out, raw))
    base = {raw/k for k in hashes}
    stop = raw/COHORT/"source"/"ScanEndTimes_DIFF_07_30.txt"
    lookup = {}
    for line in stop.read_text().splitlines()[1:]:
        if not line.strip():
            continue
        subject, pattern, end = line.split()
        key = (pattern.split("*")[1], "still" if "run-01" in pattern else "nod")
        group = lookup.setdefault(subject.rstrip("/"), {})
        if key in group:
            raise ValueError("Duplicate time")
        group[key] = clock(end)
    if len(lookup) != 10:
        raise ValueError("Participant count changed")
    rows = []
    for subject, ends in sorted(lookup.items()):
        times = sorted(p for p in base if subject in p.parts and p.name.endswith("_TIM.tst"))
        matched = windows(base, ends, times, paired=paired)
        for condition in ("pmcoff", "pmcon"):
            for trim in (0, 5):
                row = dict(person=subject, correction=condition, trim=trim)
                for name in ("still", "nod"):
                    key = condition, name
                    row[name] = reduce_window(matched[key], ends[key], trim)
                rows.append(row)
    save(out, "optical_paired" if paired else "optical", hashes, rows, summary(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("--paired", action="store_true")
    args = p.parse_args()
    run(args.out, args.raw, args.paired)
