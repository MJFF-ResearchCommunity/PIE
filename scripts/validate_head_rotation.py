"""Apply physical direction tests to real schedules and simulated pose pairs."""
import argparse
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from human_acquisition_inputs import RAW
from human_acquisition_lock import study
from pie.imaging.coordinate_transfer import fsl_to_ras
from pie.imaging.dwi_pose import mean_pose, pose_span
from pie.imaging.diffusion_trace import rigid_angle
from pie.imaging.head_rotation import ANGLES, anatomy_axes, classify_pair, held_seconds, separated_design
from pie.imaging.origin_phantom import STARTS
from pie.imaging.rotation_phantom import SCENES, pose_challenge
from pie.imaging.signal_map_evidence import interval
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from validate_origin_phantom import registered_anatomies

PLAN = "9900922c0bdb784a8249f97504f37ba38fde047637739066f1400e9fe64cc1d8"
# The public protocol omits one administrative sentence. The analysis is unchanged.
PUBLIC_PLAN = "69ee753627bc6756f0df90a9d0bb365c43d367864c95ef16929a54a350412154"
NATIVE = "4151c88c2bb034ab39b789ca7bccdbfdb43e9188fdb08b98b25f5f945bd93082"
OPTICAL = "42ec173e050efc6409107b253fcbf905998bf20d8744c3507f383f2998bb5399"


def observed(root):
    native = checked(root/"native_pose_records.json", NATIVE)
    if native["inputs"] != study(root, root/"raw", RAW+"/"):
        raise ValueError("Changed movement data")
    runs = [{v["index"]: v for v in native["rows"] if v["run"] == name and v["rotation"] is not None}
            for name in ("still", "movement")]
    ids = sorted(i for i in runs[0].keys() & runs[1].keys() if all(group[i]["b"] == 2000 for group in runs))
    scanner, head, means, stability = [], [], [], []
    for j, rows in enumerate(runs, 1):
        base = root/"raw"/RAW/"sub-01"/"dwi"/f"sub-01_run-{j}_dwi"
        affine = nib.load(str(base)+".nii.gz").affine
        if not (np.loadtxt(base.with_suffix(".bval"))[ids] == 2000).all():
            raise ValueError("Misaligned b-values")
        g = fsl_to_ras(np.loadtxt(base.with_suffix(".bvec"))[:, ids], affine)
        scanner.append(g)
        head.append(anatomy_axes(g, [rows[i]["rotation"] for i in ids]))
        baseline = [r["rotation"] for r in rows.values() if r["b"] == 0]
        mean = mean_pose(baseline)
        stability.append(bool(len(baseline) == 5 and max(rigid_angle(np.array(r).T @ mean) for r in baseline) <= 2.))
        means.append(mean)
    data = separated_design(scanner, head)
    data.update(stability=stability, pose=float(pose_span(means)))
    data["adequate"] = (all(stability) and data["pose"] >= 15 and len(ids) >= 48
                        and data["poses"]["0"]["relative_rms"][1] >= .25)
    logs = checked(root/"optical_paired_records.json", OPTICAL)["rows"]
    trace, summary = {}, {}
    for k in ("pmcoff", "pmcon"):
        rows = [x for x in logs if x["trim"] == 0 and x["correction"] == k]
        if len(rows) != 10 or len({x["person"] for x in rows}) != 10:
            raise ValueError("Unpaired motion traces")
        trace[k] = [held_seconds(x["nod"]["means"]) for x in rows]
        summary[k] = {name: dict(median=float(np.median([x[name] for x in trace[k]])),
                                 maximum=max(x[name] for x in trace[k]),
                                 reached=sum(x[name] >= 15 for x in trace[k])) for name in ("stable", "displaced")}
    return trace, dict(gradient=data, trace=summary)


def summarize(rows):
    if len(rows) != 100:
        raise ValueError("Incomplete simulation roster")
    report = {}
    for angle in map(str, ANGLES):
        table, ratings, support = {}, {}, {}
        for start in STARTS:
            pairs = [r[angle][start] for r in rows]
            ratings[start] = {}
            results = {}
            for scene in SCENES:
                decisions = [classify_pair([s.get(scene, s) for s in pair]) for pair in pairs]
                ratings[start][scene] = decisions
                results[scene] = dict(Counter(decisions))
            for key in ("overlap", "distance"):
                x = np.array([np.mean([s.get(key, np.nan) for s in pair]) for pair in pairs])
                results[key] = interval(x[np.isfinite(x)])
                if key == "overlap":
                    support[start] = x
            table[start] = results
        gain = support["qsm"]-support["t1"]
        table["overlap_gain"] = interval(gain[np.isfinite(gain)])
        for scene in ("anatomy", "scanner"):
            a, b = [np.array(ratings[k][scene]) == scene for k in ("qsm", "t1")]
            table[scene+"_gain"] = dict(qsm_only=int(sum(a & ~b)), t1_only=int(sum(b & ~a)))
        report[angle] = table
    main = report["25"]["qsm"]
    report["checks"] = dict(complete=all(main[s].get("missing", 0) <= 10 for s in SCENES),
                            anatomy=main["anatomy"].get("anatomy", 0) >= 80,
                            scanner=main["scanner"].get("scanner", 0) >= 80,
                            blank=sum(main["blank"].get(s, 0) for s in ("anatomy", "scanner")) <= 5,
                            zero=all(report["0"]["qsm"][s].get(k, 0) == 0
                                     for s in SCENES for k in ("anatomy", "scanner")))
    report["passed"] = all(report["checks"].values())
    return report


def run(out, prior, source, frozen):
    if signature(out/"rotation.md") not in (PLAN, PUBLIC_PLAN):
        raise ValueError("Changed rotation plan")
    traces, measured = observed(prior)
    cases = []
    for case, labels, affine, predictions in registered_anatomies(source, frozen):
        cases.append(pose_challenge(case, labels, affine, predictions))
        if (case+1) % 10 == 0:
            print("Rotated", case+1, flush=True)
    seal(out/"rotation_records.json", dict(optical=traces, cases=cases))
    seal(out/"rotation.json", dict(observed=measured, simulated=summarize(cases)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "prior", "source", "frozen"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
