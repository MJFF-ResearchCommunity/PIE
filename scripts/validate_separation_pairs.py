"""Check spatial specificity across repeated human DWI visits and scanner pairs."""
import argparse
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.separation_pairs import prepare_side, spatial_pair, spatial_summary
from prepare_joint_repeats import PANELS, validate_visits
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from train_neighbor_atlas import load_atlas
from validate_joint_repeats import LOCKS
from validate_tissue_separation import SUPPORT


def measure(visits, panel, atlas, *, template=None):
    rows = checked(visits/(panel+"_inputs.json"), LOCKS[panel])
    validate_visits(rows, panel)
    results = dict(strict=[], support=[])
    for i, row in enumerate(rows):
        path = visits/panel/f"{i}.npz"
        if signature(path) != row["digest"]:
            raise ValueError("Changed native inputs")
        with np.load(path, allow_pickle=False) as sample:
            if not np.array_equal(sample["to_source"], row["mapping"]):
                raise ValueError("Changed registration")
            counts = np.unique(sample["b"][sample["b"] > 50], return_counts=True)
            expected = ([500, 1500], [15, 60]) if panel == "later" else ([1000, 2000], [50, 50])
            if any(not np.array_equal(c, n) for c, n in zip(counts, expected, strict=True)):
                raise ValueError("Unexpected gradient table")
            current = [prepare_side(sample, side, [20261223, PANELS[panel], i, side], atlas, template=template)
                       for side in (0, 1)]
        if i % 2:
            for key in results:
                results[key].append(spatial_pair(previous, current, allow_empty=key == "support"))
            for method, v in results["strict"][-1].items():
                if "missing" not in v and v != results["support"][-1][method]:
                    raise ValueError("Observed result changed on identical support")
            print(panel, len(results["strict"]), flush=True)
        previous = current
    return results


def run(out, visits):
    if signature(out/"support.md") != SUPPORT:
        raise ValueError("Changed human study follow-up")
    atlas = load_atlas(out)
    rows = {p: measure(visits, p, atlas) for p in PANELS}
    report = {p: {k: spatial_summary(values, PANELS[p]//2) for k, values in rows[p].items()}
              for p in PANELS}
    seal(out/"human_records.json", rows)
    seal(out/"human.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("visits", type=Path)
    run(**vars(parser.parse_args()))
