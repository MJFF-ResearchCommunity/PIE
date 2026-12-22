"""Rescore locked sampling grids without changing any voxel choices."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.individual_nigra import require_grid
from pie.imaging.nigral_sampling import MANUAL
from pie.imaging.qsm_evidence import geometry_summary, sampled_overlap
from prepare_nigral_shift import original
from validate_individual_nigra import cases, digest, read


def run(out, source):
    plan = out / "release/registration/integration.md"
    if digest(plan) != "63034c0d8fcbae83132f63abd26897ec42eee594c809bf02e0dae86362c4f246":
        raise ValueError("Wrong integration plan")
    for line in plan.read_text().splitlines()[-3:]:
        value, name = line.split()
        if digest(out / name) != value:
            raise ValueError("Changed geometry evidence")
    files = cases(source, "val")
    hashes = json.loads((out / "grids.json").read_bytes())
    prior = json.loads((out / "geometry_records.json").read_bytes())
    rows = {5: [], 6: [], 12: []}
    with ZipFile(files[0][0]) as archive:
        for i, ((_, key), lock, old) in enumerate(zip(files, hashes, prior, strict=True)):
            data = original(out / "grids" / f"{i}.npz", lock)
            manual = read(archive, key, "QSM_mask")
            require_grid(manual, data["affine"])
            truth = np.asarray(manual.dataobj)
            for n, records in rows.items():
                values = {}
                for k in sorted(old):
                    values[k] = [
                        sampled_overlap(data[k], data[k+"_grid"], truth, manual.affine,
                                        side=side, code=code, subdivisions=n)
                        for side, code in enumerate(MANUAL, 101)
                    ]
                if n == 5 and values != old:
                    raise ValueError("Cannot reproduce primary scoring")
                records.append(values)
    results = {}
    scores = {}
    for n, records in rows.items():
        summary = geometry_summary(records, planned=100)
        if n == 5 and summary != json.loads((out / "geometry.json").read_bytes()):
            raise ValueError("Changed geometry summary")
        x = np.array([[r[k] for k in sorted(r)] for r in records], float)
        if not np.isfinite(x).all():
            raise ValueError("Incomplete sides for integration comparison")
        scores[n] = x
        passed = (x >= .75).all((1, 2))
        baseline = (scores[5] >= .75).all((1, 2))
        summary.update(gained=int((passed & ~baseline).sum()), lost=int((~passed & baseline).sum()))
        results[str(n)] = summary
    delta = np.abs(scores[6]-scores[12])*100
    results["even_max_pp"] = dict(unrotated=float(delta[:, :4].max()), rotated=float(delta[:, 4:].max()))
    seal(out / "integration_records.json", {str(n): rows[n] for n in (6, 12)})
    seal(out / "integration.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
