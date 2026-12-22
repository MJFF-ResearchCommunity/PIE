"""Apply the locked anatomical experiment to the entire Ruijin validation panel."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.anatomical_phantom import simulate_side
from pie.imaging.individual_nigra import require_grid
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from validate_individual_nigra import cases, read

PLAN = "2553dd73452373df682776a19815bae9f51b67aa4a5e0fc732cebfeebab30967"
INVENTORY = "dff88a528fa5079759a2c8954e03056c52192b51e7eb7b600b62a151dac1c8cd"


MECHANISM = "19403c3b78168fe381a35dae8d98823cab31c202d2b2fecde4eca24a86e545e7"
BASELINE = "6071854e9cd9126fdbad903ad8ffdc1609a9f1b026f3f1bc8f264731c6e5291b"


def run(out, source, frozen, factorial=False):
    from pie.imaging.anatomical_evidence import tissue_diagnostic
    from pie.imaging.anatomical_phantom import CONDITIONS

    if factorial and signature(out / "mechanism.md") != MECHANISM:
        raise ValueError("Mechanism plan differs")
    if signature(out / "plan.md") != PLAN:
        raise ValueError("Simulation plan differs")
    roster = cases(source, "val")
    locks = checked(frozen / "frozen.json", INVENTORY)["ruijin"]
    experiments = {k: [] for k in CONDITIONS}
    result = experiments["original"]
    with ZipFile(roster[0][0]) as archive:
        for i, ((_, key), record) in enumerate(zip(roster, locks, strict=True)):
            path = frozen / "frozen" / f"{i}.npz"
            if signature(path) != record["digest"]:
                raise ValueError("Changed anatomical predictions")
            with np.load(path, allow_pickle=False) as full:
                predictions = dict(qsm=full["labels"], t1=full["t1"])
                affine = full["affine"]
            truth = read(archive, key, "QSM_mask")
            require_grid(truth)
            labels = np.asarray(truth.dataobj)
            if (not np.array_equal(affine, truth.affine) or not np.isfinite(labels).all()
                    or not np.array_equal(labels, labels.astype(np.uint8))):
                raise ValueError("Unexpected anatomical labels or affine")
            labels = labels.astype(np.uint8)
            for visit in (0, 1):
                for side in (0, 1):
                    trial = simulate_side(i, visit, side, labels, affine, predictions, factorial=factorial)
                    if factorial:
                        for name, row in trial.items():
                            experiments[name].append(row)
                    else:
                        result.append(trial)
            if (i+1) % 5 == 0:
                print(i+1, "anatomies", flush=True)
    seal(out / "anatomy_records.json", result)
    if factorial:
        if signature(out / "anatomy_records.json") != BASELINE:
            raise ValueError("Original counterfactual differed")
        seal(out / "mechanism.json", tissue_diagnostic(experiments))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "frozen"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--factorial", action="store_true")
    run(**vars(parser.parse_args()))
