"""Stress-test sampling geometry at two positions against frozen Ruijin reference labels."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from nibabel.affines import apply_affine
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.individual_nigra import PATCH, require_grid
from pie.imaging.nigral_reference import paired_geometry, posterior_selections, reference_containment, sample_count
from pie.imaging.nigral_sampling import MANUAL, ORIGIN
from train_nigral_transfer import PREDICTIONS
from validate_individual_nigra import cases, digest, read

TRANSFER = "3c107834db88601f21fea534c1a93fcda8f7942fbeea9266f8b2d8aabfdececf"


def select_positions(patch, affine, spacing=2., volume=None):
    center = apply_affine(affine, ORIGIN + (np.asarray(PATCH) - 1)/2)
    shape = (48, 40, 32) if spacing == 2. else (64, 54, 44)
    grids = []
    for theta, offset in ((0, 0.), (10, .5)):
        c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
        dest = np.eye(4)
        dest[:3, :3] = spacing * np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        dest[:3, 3] = center - dest[:3, :3] @ ((np.array(shape) - 1)/2 - offset)
        grids.append((dest, posterior_selections(patch, affine, shape, dest, np.eye(4), volume_mm3=volume)))
    return grids


def run(folder, source, transfer, *, spacing=2., volume=None):
    student, teacher = transfer / "student-predictions.npz", source / "predictions.npz"
    if digest(student) != TRANSFER or digest(teacher) != PREDICTIONS:
        raise ValueError("Changed archived model outputs")
    records = cases(source, "val")
    keys = [k for _, k in records]
    with np.load(student, allow_pickle=False) as a, np.load(teacher, allow_pickle=False) as b:
        if (a["keys"].tolist() != keys or b["keys"].tolist() != keys
                or not np.array_equal(a["affines"], b["affines"])):
            raise ValueError("Reference order or grid mismatch")
        masks = dict(t1=a["masks"], multimodal=b["individual"])
        affines = a["affines"]
    results = {k: [] for k in masks}
    with ZipFile(records[0][0]) as archive:
        for i, key in enumerate(keys):
            selected = {k: select_positions(m[i], affines[i], spacing, volume) for k, m in masks.items()}
            ref = read(archive, key, "QSM_mask")
            require_grid(ref, affines[i])
            labels = np.asarray(ref.dataobj)
            if (not np.isfinite(labels).all() or not np.array_equal(labels, np.rint(labels))
                    or labels.min() < 0 or labels.max() > 16):
                raise ValueError("Unexpected deep nuclei label vocabulary")
            # The challenge reference includes multiple deep gray nuclei.
            truth = np.where(np.isin(labels, MANUAL), labels, 0).astype(np.uint8)
            for method, positions in selected.items():
                again = select_positions(masks[method][i], affines[i], spacing, volume)
                grids = []
                for (dest, regions), (_, check) in zip(positions, again):
                    row = {}
                    for name, roi in regions.items():
                        if not np.array_equal(roi, check[name]):
                            raise ValueError("Selection was not reproducible")
                        if not all(np.any(roi == code) for code in (101, 102)):
                            row[name] = None
                            continue
                        row[name] = reference_containment(
                            roi, dest, truth, ref.affine, np.eye(4), reference_codes=MANUAL)
                    grids.append(row)
                results[method].append(grids)
            if (i + 1) % 10 == 0:
                print(i + 1, "of", len(records), flush=True)
    if spacing == 2.:
        original = {k: [[{arm: grid[arm] for arm in ("full", "interior")} for grid in row]
                        for row in rows] for k, rows in results.items()}
        seal(folder / "geometry_records.json", original)
        seal(folder / "geometry.json", {k: paired_geometry(rows) for k, rows in original.items()})
    if volume is not None:
        count = sample_count(np.diag([spacing]*3 + [1.]), volume)
        output = {k: {name: paired_geometry(rows, minimum=count, comparator=name)
                      for name in ("interior", "fixed")} for k, rows in results.items()}
        prefix = "volume_" + str(round(10*spacing))
        seal(folder / (prefix + "_records.json"), results)
        seal(folder / (prefix + ".json"), dict(minimum=count, results=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "source", "transfer"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--fixed-volume", action="store_true")
    args = parser.parse_args()
    if args.fixed_volume:
        for resolution in (2., 1.5):
            run(args.folder, args.source, args.transfer, spacing=resolution, volume=96.)
    else:
        run(args.folder, args.source, args.transfer)
