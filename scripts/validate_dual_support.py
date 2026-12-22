"""Exploratory follow-up only. Keep the preregistered two-of-three result intact."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import zlib

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.dwi_support import dual_support, extract_brain
from pie.imaging.water_pairs import SEED, compare_measurements
from pie.imaging.nigral_agreement import _median
from prepare_nigral_support import checked
from prepare_scanner_diagnostics import anatomical_check
from prepare_water_fields import planned
from validate_scanner_diagnostics import read, structural


def eligibility(rows):
    accepted = []
    for r in rows:
        accepted.append(bool(r and dual_support(r["coverage"]["bet"][0], r["coverage"]["t1"][0],
                                                r["signal"]["proposed"])))
    control = [bool(r and r["accept"]["original"]) for r in rows]

    def values(decisions, key):
        return np.asarray([r[key] if accept else None for r, accept in zip(rows, decisions, strict=True)],
                          float).reshape(-1, 2)

    return dict(accepted=sum(accepted), gained=sum(a and not c for a, c in zip(accepted, control, strict=True)),
                lost=sum(c and not a for a, c in zip(accepted, control, strict=True)),
                repeat=compare_measurements(values(accepted, "mean"), values(control, "mean")),
                heldout_both=_median(values(accepted, "heldout").mean(1), SEED))


def additional(out, raw, prior, acquisition, fsl):
    rows = json.loads((out / "scanner_inputs.json").read_bytes())
    results = []
    # The input archive was verified in prepare_scanner_diagnostics.
    with ZipFile(raw / "BQMinded_data.zip") as source:
        for i, scanner, keys in planned(prior, acquisition):
            folder = raw / "BQMinded_data" / keys[0][0] / scanner
            for filename in ("T1_defaced.nii.gz", "T1_BrainMask.nii.gz"):
                path = folder / filename
                if zlib.crc32(path.read_bytes()) != source.getinfo(path.relative_to(raw).as_posix()).CRC:
                    raise ValueError("Changed anatomical inputs")
            for j in (i, i+1):
                row = rows[len(results)]
                if row["index"] != j or row["scanner"] != scanner:
                    raise ValueError("Changed scanner order")
                a = read(out, row)
                fixed = nib.Nifti1Image(a["mean"], a["affine"])
                candidate = extract_brain(fixed, fsl, scratch=out)
                xyz = nib.affines.apply_affine(fixed.affine, a["coords"])
                center = np.mean([xyz[a["side"] == k].mean(axis=0) for k in (1, 2)], axis=0)
                # Reuse the identical comparison and geometry. Here the candidate slot
                # contains b0 BET alone, with no structural or low-shell contribution.
                scores = anatomical_check(folder, fixed, dict(original=a["mask"], vote=candidate), center)
                if scores["original"] != row["brain"]["original"]:
                    raise ValueError("Structural reference or neighborhood changed")
                results.append(dict(scanner=scanner, brain=dict(original=scores["original"], bet=scores["vote"])))
    if len(results) != 20:
        raise ValueError("Missing anatomical checks")
    return results


def run(out, raw, prior, acquisition, fsl, aggregate=False):
    support = checked(out / "support_records.json", "b0ef5e3c96bd9bb40197c22d173ac01bb9831fc4893a8859e8af2cfd1dee337e")
    path = out / "additional_records.json"
    if aggregate:
        rows = json.loads(path.read_bytes())
    else:
        rows = additional(out, raw, prior, acquisition, fsl)
        seal(path, rows)
    report = {"eligibility": eligibility(support)}
    for key, n in (("all", 20), ("Skyra", 12), ("Prisma", 8)):
        use = [r for r in rows if key in ("all", r["scanner"])]
        if len(use) != n:
            raise ValueError("Missing scans")
        report[key] = structural(use, "bet")
    seal(out / "exploratory.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "raw", "prior", "acquisition", "fsl"):
        p.add_argument(key, type=Path)
    p.add_argument("--aggregate", action="store_true", help="Recalculate from saved structural scores")
    run(**vars(p.parse_args()))
