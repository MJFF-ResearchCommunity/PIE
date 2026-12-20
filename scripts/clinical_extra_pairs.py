"""Select the lowest numbered complete clinical rescan pair per new participant."""
from collections import defaultdict
from pathlib import Path
import re
import sys

from clinical_slice_inputs import ROOT, clinical_inventory, fetch_selected, hash_key
from collect_icv_repeats import seal
from validate_motion_artifacts import inventory


def extra(source, old, prior):
    known = {row["filename"].split("/")[2] for items in inventory(old, prior) for row in items.values()}
    names = [i.filename[len(ROOT):] for i in clinical_inventory(source)
             if i.filename.startswith(ROOT) and i.filename.endswith(".nii.gz")]
    known.update(k.split("/")[1] for k in names if k.startswith("3d_acquisitions/"))
    by_person = defaultdict(lambda: defaultdict(dict))
    for name in names:
        person = name.split("/")[1]
        if person in known or not name.startswith("2d_acquisitions/"):
            continue
        match = re.fullmatch(r"2d_acquisitions/(sub-\d+)/(?:ses-(\d+)/)?anat/\1(?:_ses-(\d+))?_desc-"
                             r"(motioncorrupted|artifactfree)(?:_run-(\d+))?_(T1w|T2w|FLAIR)_slice(\d+)\.nii\.gz", name)
        if not match:
            raise ValueError("Unrecognized additional patient layout")
        _, folder, ses, label, run, seq, pos = match.groups()
        if folder != ses or bool(run) == bool(ses):
            raise ValueError("Run or session identity mismatch")
        entry = by_person[person][(int(ses or run), seq)]
        key = int(label == "motioncorrupted"), int(pos)
        if key in entry:
            raise ValueError("Ambiguous slice")
        entry[key] = ROOT + name
    if len(by_person) != 8:
        raise ValueError("New clinical panel changed")
    rows = {}
    for subject, options in sorted(by_person.items()):
        for (_, seq), pair in sorted(options.items()):
            if {i for r, i in pair if r == 0} != {i for r, i in pair if r == 1}:
                continue
            pid = hash_key("clinical-numbered|" + subject)
            for (role, pos), name in pair.items():
                rows[hash_key(name)[:24]] = dict(filename=name, person=pid, seq=seq, position=pos,
                                                  group=hash_key(pid + str(role)), role=role, split="extra")
            break
        else:
            raise ValueError("Missing complete acquisition pair")
    return rows


if __name__ == "__main__":
    source, old, prior, root = map(Path, sys.argv[1:])
    root.mkdir(exist_ok=True)
    selection = extra(source, old, prior)
    seal(root / "selection.json", selection)
    fetch_selected(source, root, 4, selection)
