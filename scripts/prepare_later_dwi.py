"""Select distinct later visits in ds006072 and replay the original rigid protocol."""
import argparse
import csv
import re
from pathlib import Path
from shutil import copyfile

from collect_icv_repeats import seal
from collect_water_baselines import SCHEDULE, baseline_pairs, inventory, opposing
from external_imaging_inputs import retrieve
from external_open_inputs import BASE
from prepare_paired_dwi import signature
from prepare_water_baselines import process


def select_later(rows, files):
    """Select the first two different Between sessions per original participant.

    More than one file with identical source and gradients is a single visit.
    Refuse unresolved duplicates, including overlap with the previous panel.
    """
    rows = list(rows)
    baseline = baseline_pairs(rows, files)
    seen = {files[group[0]][1] for group in baseline}
    result = []
    for n in range(1, 8):
        who = f"P{n}"
        sessions = {}
        for row in rows:
            if row["PatientName"] != who or not re.fullmatch(who+r"_Between[0-9]+", row["SessionID"]):
                continue
            key = row["SessionNumber"]
            if not re.fullmatch("sub-"+who+r"_ses-[0-9]+", key):
                raise ValueError("Inconsistent source and session")
            prefix = "ds006072/" + key.replace("_", "/") + "/dwi/" + key + "_acq-ABCDdMRIb1500"
            images = sorted(k for k in files if k.startswith(prefix) and k.endswith("_dwi.nii"))
            if not images:
                continue
            for ext in (".nii", ".bval", ".bvec"):
                if len({files[k[:-4]+ext][1] for k in images}) != 1:
                    raise ValueError("Different acquisitions within a candidate session")
            index = int(key.split("-")[-1])
            if index in sessions:
                raise ValueError("Repeated session identifier")
            sessions[index] = images
        if len(sessions) < 2:
            raise ValueError("Missing scheduled pair")
        for index in sorted(sessions)[:2]:
            group = sessions[index]
            digest = files[group[0]][1]
            if digest in seen:
                raise ValueError("Repeat image reused within or across studies")
            seen.add(digest)
            result.append(group)
    return result


def structural_key(who, files):
    if not re.fullmatch("sub-P[1-7]", who):
        raise ValueError("Unknown participant")
    prefix = f"ds006072/{who}/"
    standard = prefix + f"ses-1/anat/{who}_ses-1_acq-t1mpr0p9mm_rec-NDNORM_run-1_T1w.nii.gz"
    alternate = prefix + f"ses-anatomical1/anat/{who}_ses-anatomical1_run-01_T1w.nii.gz"
    if standard in files:
        return standard
    return alternate if alternate in files else None


def roster(baseline):
    files = inventory(baseline)
    if signature(baseline / SCHEDULE) != "e1ff512be8026dcf6f4221414506a5a52f6d8f76422c9a0f4316ef1ca31c76f5":
        raise ValueError("Changed session schedule")
    with (baseline / SCHEDULE).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return files, select_later(rows, files), baseline_pairs(rows, files)


def run(out, baseline, anatomy, fetch_only=False):
    import json

    files, visits, _ = roster(baseline)
    if not (out / "ds006072.json").exists():
        copyfile(baseline / "ds006072.json", out / "ds006072.json")
    inventory(out)
    records, locks = [], []
    for i, group in enumerate(visits):
        key = group[0]
        structural = structural_key(key.split("/")[1], files)
        if not structural:
            raise ValueError("Missing scheduled anatomy")
        folder = anatomy if (anatomy / structural).is_file() else out
        retrieve((BASE + structural, folder / structural, *files[structural], None))
        extensions = (".bval", ".bvec", ".json", ".nii")
        paths = [key[:-4]+ext for ext in extensions]
        paths += [k[:-4]+".json" for k in group[1:]] + opposing(files, key)
        for k in paths:
            retrieve((BASE + k, out / k, *files[k], None))
        fields = ("AcquisitionTime", "PhaseEncodingDirection", "TotalReadoutTime",
                  "EchoTime", "RepetitionTime", "ReconMatrixPE", "SliceThickness")
        tables = [json.loads((out / (k[:-4]+".json")).read_bytes()) for k in group]
        if any(len({t[f] for t in tables}) != 1 for f in fields):
            raise ValueError("Conflicting sidecars")
        records.append(dict(source=signature(out / key), aliases=len(group),
                            structural=signature(folder / structural), fallback="ses-anatomical" in structural))
        print("Verified", i+1, "of", len(visits), flush=True)
        if not fetch_only:
            locks.append(process((out, out / key, i)))
    seal(out / "later_sources.json", records)
    if not fetch_only:
        seal(out / "later_rigid.json", locks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "baseline", "anatomy"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--fetch-only", action="store_true")
    run(**vars(parser.parse_args()))
