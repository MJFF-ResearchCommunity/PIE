"""Measure first, then score the BNU1 and ON-Harmony repeat panels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import nibabel as nib

from collect_icv_repeats import seal
from measure_diffusion_repeats import gradients, templates, uncompressed
from pie.imaging.repeat_diffusion import measure_repeat, paired_error

STUDIES = {
    "bnu": (57, "f98e45da7d6ddad0f617e67c60dafc94c3c8d45b2014c78230fd733c10a726ea"),
    "on": (9, "ae0dee671e0b8164d724973120e7d821f2c72dd5b62f78cda38b1282bbc4cb38"),
}


def acquire(item):
    root, prefix, multi = item
    with uncompressed(root, prefix) as img:
        return measure_repeat(img, *gradients(prefix), nominal=multi, water=multi,
                              template=nib.load(root / "T2w.nii.gz"),
                              template_mask=nib.load(root / "desc-brain_mask.nii.gz"))


def panel(root, study):
    n, digest = STUDIES[study]
    data = (root / f"manifest-{study}.json").read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected release manifest")
    rows = {}
    for key, (size, _) in json.loads(data).items():
        path = root / key
        if path.stat().st_size != size:
            raise ValueError("Acquisition size mismatch")
        if path.suffix != ".bval":
            continue
        subject = path.parents[2].name
        visit = int(path.parents[1].name[-1])
        if (subject, visit) in rows:
            raise ValueError("Ambiguous visit")
        rows[subject, visit] = path.with_suffix("")
    if len(rows) != 2 * n or set(rows) != {(s, i) for s, _ in rows for i in (1, 2)}:
        raise ValueError("Panel mismatch")
    return rows


def score(rows, study):
    if len(rows) != STUDIES[study][0] or any(set(pair) != {"1", "2"} for pair in rows.values()):
        raise ValueError("Lost a planned participant or visit")
    scans = [r for pair in rows.values() for r in pair.values()]
    out = dict(scans=len(scans), strict_inputs=sum(r["strict"] for r in scans),
               modified_volumes=sum(r["changed"] for r in scans),
               failed_placement=sum(bool(r["placement"]) for r in scans))
    goals = {"md": ("relative", (5, 10)), "fa": ("fraction", (.03, .05))}
    if study == "on":
        goals["water"] = ("points", (3, 5))
        out["voxel_counts"] = dict(sum((Counter(r.get("counts", {})) for r in scans), Counter()))
    for name, (scale, limits) in goals.items():
        pairs = [[p["1"][name], p["2"][name]] for p in rows.values()]
        out[name] = paired_error(pairs, scale=scale, limits=limits)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("stage", choices=("measure", "score"))
    parser.add_argument("--jobs", type=int, default=3)
    a = parser.parse_args()
    path = a.root / f"{a.study}-visits.json"
    if a.stage == "score":
        result = score(json.loads(path.read_text()), a.study)
        seal(a.root / f"{a.study}-results.json", result)
        return
    templates(a.root)
    rows = panel(a.root, a.study)
    work = [(a.root, p, a.study == "on") for p in rows.values()]
    measurements = {}
    with ProcessPoolExecutor(a.jobs) as pool:
        for i, ((person, visit), m) in enumerate(zip(rows, pool.map(acquire, work), strict=True)):
            measurements.setdefault(person, {})[str(visit)] = m
            print(i + 1, "/", len(rows), flush=True)
    seal(path, measurements)


if __name__ == "__main__":
    main()
