"""Compare equal-volume predicted cores against separate whole-nigra labels."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.individual_nigra import require_grid
from pie.imaging.nigral_placement import posterior_core
from pie.imaging.nigral_reference import paired_geometry, reference_containment, sample_count
from pie.imaging.nigral_sampling import MANUAL
from validate_individual_nigra import cases, digest, read
from validate_nigral_reference import select_positions, TRANSFER


def run(out, source, transfer):
    path = transfer / "student-predictions.npz"
    if digest(path) != TRANSFER:
        raise ValueError("Unrecognized model predictions")
    files = cases(source, "val")
    with np.load(path, allow_pickle=False) as data:
        if data["keys"].tolist() != [name for _, name in files]:
            raise ValueError("Reference order changed")
        masks, affines = data["masks"], data["affines"]
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    results = {}
    for size in (2., 2.5):
        rows = []
        with ZipFile(files[0][0]) as archive:
            for (_, key), mask, affine in zip(files, masks, affines, strict=True):
                grids = []
                for dest, old in select_positions(mask, affine, size, 96.):
                    rois, _ = posterior_core(mask, affine, old["full"].shape, dest, np.eye(4))
                    if not all(np.array_equal(rois[k], old[k]) for k in ("full", "fixed")):
                        raise ValueError("Changed prior selection")
                    grids.append((dest, rois))
                ref = read(archive, key, "QSM_mask")
                require_grid(ref, affine)
                raw = np.asarray(ref.dataobj)
                if (not np.isfinite(raw).all() or (raw != np.rint(raw)).any()
                        or raw.min() < 0 or raw.max() > 16):
                    raise ValueError("Unexpected reference codes")
                truth = np.where(np.isin(raw, MANUAL), raw, 0).astype(np.uint8)
                pair = []
                for dest, rois in grids:
                    row = {}
                    for k in ("fixed", "core"):
                        roi = rois[k]
                        row[k] = None
                        if all(np.any(roi == code) for code in (101, 102)):
                            row[k] = reference_containment(roi, dest, truth, ref.affine, np.eye(4),
                                                           reference_codes=MANUAL)
                    pair.append(row)
                rows.append(pair)
        seal(out / f"core_{int(size*10)}_records.json", rows)
        summary = paired_geometry(rows, minimum=sample_count(grids[0][0], 96.),
                                  baseline="fixed", comparator="core")
        ci = summary["change_pp"]["ci"]
        summary["improvement"] = bool(ci and ci[0] > 0 and summary["gained"] >= summary["lost"])
        summary["adequacy_target"] = summary["core"]["adequate"] >= 90
        results[str(size)] = summary
    seal(out / "core.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "transfer"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
