"""Select new clinical motion cohorts by release identifiers, before image access."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from clinical_slice_inputs import ROOT, clinical_inventory, fetch_selected, hash_key
from collect_icv_repeats import seal


PATTERN = re.compile(r"2d_acquisitions/(sub-\d+)/anat/\1_desc-(motioncorrupted|artifactfree)_(T1ce|T2w|FLAIR)_slice(\d+)\.nii\.gz")
EXPECTED = {"T1ce": (21, 264), "T2w": (170, 2946), "FLAIR": (182, 2124)}


def select(source):
    names = [item.filename[len(ROOT):] for item in clinical_inventory(source)
             if item.filename.startswith(ROOT) and item.filename.endswith(".nii.gz")]
    prior = {n.split("/")[1] for n in names if n.startswith("3d_acquisitions/") or
             (n.startswith("2d_acquisitions/") and "_T1w_slice" in n)}
    if len(prior) != 354:
        raise ValueError("Previous inventory changed")
    rows = {}
    used = set(prior)
    for seq, (count, images) in EXPECTED.items():
        pool = [n for n in names if n.startswith("2d_acquisitions/") and f"_{seq}_slice" in n
                and n.split("/")[1] not in prior]
        exclude = {n.split("/")[1] for n in pool if "_run-" in n or "ses-" in n}
        people = {n.split("/")[1] for n in pool} - exclude
        if len(people) != count or used.intersection(people):
            raise ValueError("Changed or overlapping participants")
        used.update(people)
        keys = {p: hash_key("PIE-motion-v2|" + p) for p in people}
        split = {p: "test" if seq == "T1ce" or i >= 106 else "fit" if i < 60 else "calibration"
                 for i, p in enumerate(sorted(people, key=keys.get))}
        pairs = Counter()
        for name in pool:
            if name.split("/")[1] not in people:
                continue
            m = PATTERN.fullmatch(name)
            if not m:
                raise ValueError("Unexpected layout")
            p, kind, modality, pos = m.groups()
            role = int(kind == "motioncorrupted")
            key = hash_key("v2-file|" + name)[:24]
            pairs[p, int(pos), role] += 1
            rows[key] = dict(person=keys[p], group=hash_key("v2-acq|" + p + "|" + kind)[:24],
                             filename=ROOT + name, role=role, position=int(pos), split=split[p], seq=modality)
        if (len(pairs) != images or any(n != 1 or pairs[p, pos, 1-r] != 1
                                        for (p, pos, r), n in pairs.items())):
            raise ValueError("Unpaired or duplicate slices")
    if len(rows) != sum(n for _, n in EXPECTED.values()):
        raise ValueError("Unexpected slice inventory")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "fetch"))
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    path = args.folder / "selection.json"
    selected = select(args.source)
    if args.action == "inventory":
        seal(path, selected)
    elif json.loads(path.read_text()) == selected:
        fetch_selected(args.source, args.folder, args.jobs, selected)
    else:
        raise ValueError("Inventory differs from release")
