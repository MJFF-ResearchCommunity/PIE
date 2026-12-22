"""Run the registered directional shuffle check on both repeat panels."""
import argparse
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.multitissue_coherence import coherence_summary, visit_controls
from prepare_joint_repeats import PANELS, validate_visits
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from validate_joint_repeats import LOCKS

PLAN = "4bacbac40aa906c760e06279fde581265bed382e456ed9dd9d296cc0f9c2453d"
RECORDS = {"later": "5db73f4d25cd51c047f8a3d754c15b365ede7baf815313b1422150a2a4683ccb",
           "scanner": "e1cd5f1bf4865b7788e354e477b0c9bbbb5ad9d8fbc09a454f7565b11969001b"}


def run(out, source):
    if signature(out / "coherence.md") != PLAN:
        raise ValueError("Changed diagnostic registration")
    reports = {}
    for panel, name in enumerate(("later", "scanner")):
        inputs = checked(source / (name+"_inputs.json"), LOCKS[name])
        validate_visits(inputs, name)
        saved = checked(out / (name+"_records.json"), RECORDS[name])
        rows = []
        for i, (row, previous) in enumerate(zip(inputs, saved, strict=True)):
            path = source / name / f"{i}.npz"
            if signature(path) != row["digest"]:
                raise ValueError("Visit changed")
            with np.load(path, allow_pickle=False) as sample:
                rows.append(visit_controls(sample, previous, panel, i))
        seal(out / (name+"_shuffle_records.json"), rows)
        reports[name] = coherence_summary(rows, PANELS[name]//2)
    seal(out / "coherence.json", reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("source", type=Path)
    run(**vars(parser.parse_args()))
