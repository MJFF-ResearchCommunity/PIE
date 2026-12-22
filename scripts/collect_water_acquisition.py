"""Freeze native posterior signals and b0 calibration data without pairing measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion

from align_nigral_transfer import corrected
from collect_icv_repeats import seal
from freewater_scanner_inputs import scanner_pairs
from measure_diffusion_repeats import antwerp, gradients, templates, uncompressed, verify
from measure_freewater_scanners import verify_order
from nigral_transfer_inputs import panel, t1_key
from pie.imaging.diffusion_repeats import posterior_samples, signal_reader
from pie.imaging.dwi import _b0_brain
from prepare_paired_dwi import signature

LOCKS = {
    "antwerp": "a57beb4272917a693a2693d193b2f70784f5435c7694198bf52277aa805d2d3f",
    "original": "9ea9c5852dcff79391320529dbd91d643544800fac1fa15e14f89aa040ed6cd6",
    "transfer": "345caab8036f047136bb71e2e430aca301e96c41dd487ebd5da5db791e142c9b",
}
SIGNALS = {
    "original": "c99199036d94fc900fc1bd0604f3fab4924267afec54f566e41fabb125e3e845",
    "transfer": "1f772e8b916ee2484599f683a1bb8e4bf049f6c1963391a71e0c6dd18d34b8d7",
}
ORDER = ("Prisma1", "Prisma2", "Skyra1", "Skyra2")


def prior(source, study):
    name = "antwerp-measurements" if study == "antwerp" else f"measured-{study}"
    path = source / (name + ".json")
    if signature(path) != LOCKS[study]:
        raise ValueError("Unexpected prior measurements")
    data = json.loads(path.read_bytes())
    if study == "antwerp":
        if len(data) != 38 or any(set(v) != set(ORDER) for v in data.values()):
            raise ValueError("Incomplete repeat roster")
        return [dict(data[k][v], key=k + "/" + v) for k in sorted(data) for v in ORDER]
    verify_order(data, study)
    manifest = source / f"signals-{study}.json"
    if signature(manifest) != SIGNALS[study] or json.loads(manifest.read_bytes()) != [
            v["digest"] for v in data]:
        raise ValueError("Changed signal manifest")
    return data


def references(image, b):
    data = signal_reader(image)((Ellipsis, b == 0))
    mask = binary_erosion(_b0_brain(data.mean(axis=-1, dtype=np.float32)))
    return data[mask]


def repeat_data(source, path, ref):
    key = path.parents[1].name + "/" + path.parent.name + path.name[3]
    meta = json.loads(path.with_suffix(".json").read_bytes())
    b, v = gradients(path)
    if (key != ref["key"] or not np.allclose([meta["EchoTime"], meta["RepetitionTime"]],
                                              [.107, 8.1], rtol=0, atol=1e-8)
            or not np.array_equal(np.flatnonzero(b == 0), [0, 1, 31, 61, 91, 121])):
        raise ValueError("Unexpected protocol or order")
    with uncompressed(source, path) as image:
        qc, sample = posterior_samples(image, b, v, template=nib.load(source / "T2w.nii.gz"),
                                      template_mask=nib.load(source / "desc-brain_mask.nii.gz"))
        if (abs(qc["dice"] - ref["dice"]) > 1e-6
                or (sample is None) != (ref["issue"] == "placement")):
            raise ValueError("Placement did not reproduce")
        if sample is None:
            return dict(key=key, placed=False, issue="placement")
        y, _, _, sides, _ = sample
        return dict(key=key, placed=True, y=y, side=sides, b=b, v=v,
                    references=references(image, b), te=meta["EchoTime"], tr=meta["RepetitionTime"])


def scanner_data(source, study, j, row, ref):
    path = source / f"signals-{study}" / f"{j}.npz"
    if signature(path) != ref["digest"] or t1_key(row[2]) != ref["key"]:
        raise ValueError("Incorrect source signals")
    if not ref["placed"]:
        return dict(key=ref["key"], placed=False, issue=ref["issue"])
    image, b, v, digest = corrected(row)
    with np.load(path, allow_pickle=False) as a:
        if (a["digest"].item() != digest or not np.array_equal(b, a["b"])
                or not np.array_equal(v, a["v"]) or a["key"].item() != ref["key"]):
            raise ValueError("Changed source or gradients")
        y = a["signals"]
        if not np.array_equal(y, signal_reader(image)(tuple(a["indices"].T))):
            raise ValueError("Incorrect spatial correspondence")
        return dict(key=ref["key"], placed=True, y=y, side=a["side"], b=b, v=v,
                    references=references(image, b), te=a["te"], tr=a["tr"])


def save(item):
    folder, source, study, j, row, ref = item
    target = folder / f"{j}.npz"
    result = (repeat_data(source, row, ref) if study == "antwerp"
              else scanner_data(source, study, j, row, ref))
    if target.exists():
        with np.load(target, allow_pickle=False) as previous:
            if set(previous) != set(result) or any(not np.array_equal(previous[k], v)
                                                   for k, v in result.items()):
                raise ValueError("Recomputed signal archive differs")
    else:
        with target.open("xb") as handle:
            np.savez_compressed(handle, **result)
    return j, signature(target)


def collect(args):
    source, study = args.source, args.study
    old = prior(source, study)
    if study == "antwerp":
        tables = antwerp(source)
        verify(tables, "antwerp")
        templates(source)
        rows = [tables[tuple(r["key"].split("/"))] for r in old]
    elif study == "original":
        rows = panel(args.transfer, args.earlier)
    else:
        rows = scanner_pairs(source)
    folder = args.root / study
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    print("Verified", len(rows), "acquisitions", flush=True)
    tasks = [(folder, source, study, i, row, ref)
             for i, (row, ref) in enumerate(zip(rows, old, strict=True))]
    with ProcessPoolExecutor(args.jobs) as pool:
        values = [None] * len(tasks)
        for n, result in enumerate(as_completed(pool.submit(save, task) for task in tasks), 1):
            j, digest = result.result()
            values[j] = digest
            if n % 10 == 0:
                print("Collected", n, flush=True)
    seal(args.root / f"inputs-{study}.json", values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("study", choices=tuple(LOCKS))
    p.add_argument("--transfer", type=Path)
    p.add_argument("--earlier", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    if args.study == "original" and not (args.transfer and args.earlier):
        p.error("Original scanner panel needs --transfer and --earlier")
    collect(args)
