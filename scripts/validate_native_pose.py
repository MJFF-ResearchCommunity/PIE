"""Native rigid DWI motion screen for OpenNeuro ds002087."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

from human_acquisition_inputs import RAW
from human_acquisition_lock import save, study
from pie.imaging.diffusion_trace import rigid_angle
from pie.imaging.dwi_pose import estimate_pose, mean_pose, pose_span
from pie.imaging.dwi_schedule import compare_schedules


def run(out, raw):
    hashes = study(out, raw, RAW+"/")
    rows, tables, affines, means = [], [], [], []
    summary = {}
    for run_id, name in enumerate(("still", "movement"), 1):
        stem = raw/RAW/"sub-01"/"dwi"/f"sub-01_run-{run_id}_dwi"
        b, g = (np.loadtxt(stem.with_suffix(s)) for s in (".bval", ".bvec"))
        img = nib.load(str(stem)+".nii.gz")
        if len(img.shape) != 4 or img.shape[-1] != len(b) or not np.any(b <= 50):
            raise ValueError("Incomplete diffusion data")
        tables.append((b, g))
        affines.append(img.affine)
        data = np.asarray(img.dataobj, dtype=np.float32)
        if run_id == 1:
            reference = data[..., np.flatnonzero(b <= 50)[0]].copy()
        accepted, low = [], []
        for j, level in enumerate(b):
            fit = estimate_pose(reference, data[..., j], affines[0], img.affine)
            r = fit.rotation
            if r is not None:
                accepted.append(r)
                if level <= 50:
                    low.append(r)
            rows.append(dict(run=name, index=j, b=level, cycle=fit.cycle_degrees,
                             reason=fit.reason, rotation=None if r is None else r.tolist()))
            if j % 10 == 0:
                print(name, j, len(accepted), flush=True)
        del data
        complete = len(low) == (b <= 50).sum()
        mean = mean_pose(low) if complete else None
        means.append(mean)
        summary[name] = dict(frames=len(b), accepted=len(accepted),
                             span=pose_span(accepted) if len(accepted) > 1 else None,
                             above=sum(rigid_angle(r) >= 15. for r in accepted),
                             b0_count=int((b <= 50).sum()), b0_accepted=len(low),
                             b0_span=pose_span(low) if len(low) > 1 else None,
                             stable=bool(complete and max(rigid_angle(r.T @ mean) for r in low) <= 2.))
    summary["coverage_pass"] = all(row["accepted"] >= .9*row["frames"] for row in summary.values())
    summary["b0_separation"] = None if any(m is None for m in means) else pose_span(means)
    summary["schedule"] = compare_schedules(*tables, affines=affines)
    save(out, "native_pose", hashes, rows, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("raw", type=Path)
    args = p.parse_args()
    run(args.out, args.raw)
