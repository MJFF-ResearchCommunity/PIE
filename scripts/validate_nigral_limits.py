"""Evaluate anatomical limits after freezing every automated translation."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from pie.imaging.individual_nigra import require_grid
from pie.imaging.nigral_manual import manual_header_views
from pie.imaging.nigral_rank_metrics import (
    containment_ceiling, posterior_reference_proxy, rank_comparison, side_containment,
)
from pie.imaging.nigral_sampling import MANUAL
from prepare_nigral_shift import checked_choices, original, verified
from validate_ahead_nigra import source as ahead_source
from validate_ahead_rank import VIEWS
from validate_cit168 import reader_union, source as cit_source
from validate_individual_nigra import cases, read
from validate_musus import reference
from validate_nigral_rank import SCALES


def compare(data, shifted, truth, grid, codes, prior):
    transform = data.get("transform", np.eye(4))
    proxy = posterior_reference_proxy(truth, grid, codes)
    result = {}
    for mm in SCALES:
        entry = {name: [] for name in ("original", "ceiling", "shifted", "before_proxy", "after_proxy")}
        for pos in (0, 1):
            prefix = f"{mm}_{pos}_"
            target = data[prefix+"grid"]
            before = data[prefix+"assisted"]
            after = shifted[prefix+"assisted"]
            for name, mask in (("original", before), ("shifted", after), ("ceiling", data[prefix+"full"]),
                               ("before_proxy", before), ("after_proxy", after)):
                values = []
                for side, code in enumerate(codes, 101):
                    is_proxy = name.endswith("_proxy")
                    metric = containment_ceiling if name == "ceiling" else side_containment
                    values.append(metric(mask, target, proxy if is_proxy else truth, grid,
                                         transform, side=side, code=side-100 if is_proxy else code))
                entry[name].append(values)
        if entry["original"] != prior[mm]["assisted"]:
            raise ValueError("Original susceptibility measurements differ")
        for a, b in zip(np.ravel(entry["original"]), np.ravel(entry["ceiling"])):
            if (a is None) != (b is None) or (a is not None and a > b+1.e-10):
                raise ValueError("Reference bound below a feasible result")
        result[mm] = entry
    return result


def paired_limits(rows):
    result = {}
    if len(rows) != 100:
        raise ValueError("Require 100 cases")
    for mm in SCALES:
        panel = [row[mm] for row in rows]
        summary = rank_comparison(panel, planned=100, baseline="original", comparators=("shifted",))
        posterior = rank_comparison(panel, planned=100, baseline="before_proxy", comparators=("after_proxy",))
        possible = np.asarray([r["ceiling"] for r in panel], float).min((1, 2))
        passed = int(np.sum(possible >= .75))
        lower = posterior["after_proxy"]["change_pp"]["ci"]
        summary.update(ceiling_pass=passed, unavoidable=100-passed,
                       proxy_change_pp=posterior["after_proxy"]["change_pp"],
                       target=summary["shifted"]["adequate"] >= 90,
                       location_improved=bool(summary["shifted"]["improved"] and lower and lower[0] >= 0))
        result[mm] = summary
    return result


def transfer_limits(rows):
    result = {}
    for mm in SCALES:
        result[mm] = {}
        for name in rows[0][0][mm]:
            values = np.array([[view[mm][name] for view in r] for r in rows], float)
            minima = values.min(axis=(1, 2, 3))
            result[mm][name] = dict(passed=int((minima >= .75).sum()),
                                    complete=int(np.isfinite(minima).sum()),
                                    worst=float(minima.min()) if np.isfinite(minima).all() else None)
    return result


def reader_limits(out):
    lock = verified(out, "cit_selection", "4d9cd573ce6154b9b0a2e6151431715ae6cc773d0d2706c9450d74da5c812f9b")
    data = original(out / "cit.npz", lock["digest"])
    result = {mm: [] for mm in SCALES}
    for observer in range(3):
        image = nib.load(cit_source(out, f"obs-{observer:02d}_label_mean.nii.gz"))
        truth = reader_union(image, data)
        for mm in SCALES:
            pair = []
            for j in range(2):
                key = f"{mm}_{j}_"
                pair.append(containment_ceiling(data[key+"full"], data[key+"grid"], truth, image.affine,
                                                data["transform"], side=101))
            result[mm].append(pair)
        del truth
    return result


def shifts(entries):
    x = np.asarray([r["distance_mm"] for r in entries])
    return dict(moved=int((x > 0).sum()), n=len(x), max_mm=float(x.max()), median_mm=float(np.median(x)))


def run(out, source, prior):
    changes = json.loads((out / "translated.json").read_bytes())
    ruijin, ahead, musus = checked_choices(out)
    shifted = out / "moved"
    previous = verified(out, "ruijin_records", "1dd1aa6b70e8f202722e3e028259e013502d6e561dcb9963330e4efe10884d45")
    files = cases(source, "val")
    rows = []
    schedule = zip(files, ruijin, changes["ruijin"], previous, strict=True)
    with ZipFile(files[0][0]) as archive:
        for i, ((_, key), lock, new, control) in enumerate(schedule):
            data = original(out / "choices" / f"{i}.npz", lock)
            revised = original(shifted / f"{i}.npz", new["digest"])
            image = read(archive, key, "QSM_mask")
            require_grid(image, data["affine"])
            rows.append(compare(data, revised, np.asarray(image.dataobj), image.affine, MANUAL, control))
            if (i+1) % 20 == 0:
                print("Scored", i+1, flush=True)
    result = dict(ruijin=paired_limits(rows), movement=dict(ruijin=shifts(changes["ruijin"])))
    seal(out / "limits_ruijin_records.json", rows)

    examples = []
    previous = verified(out, "ahead_records", "aa7b2e073f2e5892f35fbeddf5ec0c8e7ab13f86b99009eb1a880fb63c2d9b35")
    for i, (lock, new, baseline) in enumerate(zip(ahead, changes["ahead"], previous, strict=True), 1):
        data = original(out / "ahead" / f"{i}.npz", lock)
        revised = original(shifted / f"ahead{i}.npz", new["digest"])
        folder = prior / "ahead"
        with (ahead_source(folder, i) as (t1,), ahead_source(folder, i, qsm=True) as (qsm,),
              ahead_source(folder, i, labels=True) as (left, right)):
            truth, views = manual_header_views(t1, qsm, left, right)
        examples.append([compare(data, revised, truth, views[k]["affine"], (1, 2), baseline[k]) for k in VIEWS])
        del truth
    if len(examples) != 3:
        raise ValueError("Require all transfer examples")
    result["ahead"] = transfer_limits(examples)
    result["movement"]["ahead"] = shifts(changes["ahead"])
    seal(out / "limits_ahead_records.json", examples)

    data = original(out / "musus.npz", musus["digest"])
    revised = original(shifted / "musus.npz", changes["musus"]["digest"])
    before = verified(out, "musus", "47981e6a716ca953f851c3666c40ffd66f23e313c9c7ef2262bc8236bda99296")
    previous = {mm: dict(assisted=before["grid"][mm]["assisted"]["positions"]) for mm in SCALES}
    truth, grid, _ = reference(out, data)
    single = compare(data, revised, truth, grid, (1, 2), previous)
    result["musus"] = transfer_limits([[single]])
    result["movement"]["musus"] = shifts([changes["musus"]])
    seal(out / "limits_musus_records.json", single)
    result["cit"] = reader_limits(out)
    seal(out / "limits.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "prior"):
        p.add_argument(key, type=Path)
    p.add_argument("--academic-research", action="store_true")
    args = p.parse_args()
    if not args.academic_research:
        p.error("MuSus-100 is licensed for noncommercial research only")
    run(args.out, args.source, args.prior)
