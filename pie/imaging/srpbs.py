"""Verify and stage the DecNef SRPBS travelling-subject T1 release (v3).

The original archive stays local. Only T1 scans selected using acquisition
metadata enter the output. Neither segmentation nor outcome-based replacement
is performed. The selection ledger contains study codes and stays private.

    python -m pie.imaging.srpbs SRPBS_TS.tar.gz /private/new-directory
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tarfile
import tempfile

import nibabel as nib
import pandas as pd

from pie.imaging.travelling import select_travelling_t1, verify_travelling_selection

RELEASE_MD5 = "5a34c6c39702c20008d7958e25b0bb66"
_SOURCE = "SRPBS_TS/sourcedata/"
_SESSION = re.compile(r"(sub-[A-Za-z0-9]+)/\1_sessions\.tsv")
_T1 = re.compile(
    r"(sub-[A-Za-z0-9]+)/(ses-[A-Za-z0-9]+)/anat/"
    r"(\1_\2(?:_[A-Za-z]+-[A-Za-z0-9]+)*_T1w)\.(json|nii(?:\.gz)?)"
)
_DEVICE = ("Manufacturer", "ManufacturersModelName", "DeviceSerialNumber", "MagneticFieldStrength")
_PROTOCOL = ("RepetitionTime", "EchoTime", "FlipAngle", "SoftwareVersions", "ScanningSequence")
_BUFFER = 1024 * 1024


def _verify(source):
    # MD5 is the distributor's transport checksum. Pin local provenance with SHA-256.
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    while block := source.read(4 * _BUFFER):
        md5.update(block)
        sha.update(block)
    if md5.hexdigest() != RELEASE_MD5:
        raise ValueError("SRPBS checksum mismatch. Check for a partial download or new release.")
    source.seek(0)
    return sha.hexdigest()


def _table(raw, fields):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t")
    if (not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames)
            or not set(fields) <= set(reader.fieldnames)):
        raise ValueError("Unexpected SRPBS metadata columns")
    rows = []
    for row in reader:
        if None in row or any(row[k] is None for k in fields):
            raise ValueError("Malformed SRPBS metadata row")
        rows.append({k: row[k].strip() for k in fields})
    return rows


def _voxel_hash(path):
    """Hash stored NIfTI-1 voxel bytes independently of gzip and header metadata."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as src:
        header = nib.Nifti1Header.from_fileobj(src)
        offset = int(header.get_data_offset())
        size = math.prod(header.get_data_shape()) * header.get_data_dtype().itemsize
        if (header["magic"] != b"n+1" or not 352 <= offset <= 8 * _BUFFER
                or not 0 < size <= 512 * _BUFFER):
            raise ValueError("Unexpected single-file T1 NIfTI layout")
        src.seek(offset)
        h = hashlib.sha256()
        while size:
            block = src.read(min(size, _BUFFER))
            if not block:
                raise ValueError("Truncated T1 array")
            h.update(block)
            size -= len(block)
        if src.read(1):
            raise ValueError("Unexpected bytes after T1 array")
        return h.hexdigest()


def _read_release(source, scratch):
    tables, images, sidecars = {}, {}, {}
    names = set()
    with gzip.GzipFile(fileobj=source) as gz, tarfile.open(
        mode="r|", fileobj=gz, bufsize=256 * 1024
    ) as tar:
        for member in tar:
            name = member.name
            if member.isdir() or name.rsplit("/", 1)[-1].startswith("._"):
                continue
            if not member.isfile() or ".." in name.split("/") or name.startswith("/") or "\\" in name:
                raise ValueError("Unsafe archive entry")
            if name in names:
                raise ValueError("Repeated archive path")
            names.add(name)
            path = name.removeprefix(_SOURCE)
            match = _T1.fullmatch(path) if name.startswith(_SOURCE) else None
            if match and match[4] != "json":
                if match[3] in images or not 0 < member.size <= 256 * _BUFFER:
                    raise ValueError("Invalid or duplicate T1 image")
                # Never pass an archive path to an extraction routine.
                local = scratch / (str(len(images)) + "." + match[4])
                sha = hashlib.sha256()
                with tar.extractfile(member) as src, local.open("xb") as dst:
                    while block := src.read(_BUFFER):
                        sha.update(block)
                        dst.write(block)
                images[match[3]] = dict(sub=match[1], session=match[2], file=path,
                                        sha256=sha.hexdigest(), voxel_sha256=_voxel_hash(local),
                                        local=local.name)
            elif match or name == "SRPBS_TS/QC/group_T1w.tsv" or (
                name.startswith(_SOURCE) and (path == "participants.tsv" or _SESSION.fullmatch(path))
            ):
                if member.size > 8 * _BUFFER:
                    raise ValueError("Oversized SRPBS metadata")
                raw = tar.extractfile(member).read()
                if match:
                    header = json.loads(raw)
                    sidecars[match[3]] = {k: header.get(k) for k in _DEVICE + _PROTOCOL}
                else:
                    tables[name] = raw
            elif "/anat/" in name and name.endswith((".nii", ".nii.gz")):
                raise ValueError("Unrecognized structural image layout")
        # Ensure gzip verifies the trailer even if tar reached its end marker first.
        while gz.read(_BUFFER):
            pass
    return tables, images, sidecars


def _panel(tables, images, sidecars):
    roster = _table(tables[_SOURCE + "participants.tsv"], ["participant_id", "age", "sex"])
    people = {}
    for item in roster:
        pid = item["participant_id"]
        age = float(item["age"])
        if (not re.fullmatch(r"sub-[A-Za-z0-9]+", pid) or not 0 < age < 130
                or item["sex"] not in ("F", "M")):
            raise ValueError("Invalid SRPBS participant metadata")
        people[pid] = dict(age=age, sex=int(item["sex"] == "M"))
    if len(people) != 9 or len(roster) != 9:
        raise ValueError("Expected exactly nine unique travellers")
    sessions = {}
    for pid in people:
        fields = ["session_id", "site", "day", "phase", "manufacture", "coil", "scanner"]
        for row in _table(tables[f"{_SOURCE}{pid}/{pid}_sessions.tsv"], fields):
            key = (pid, row["session_id"])
            if key in sessions:
                raise ValueError("Ambiguous SRPBS session")
            sessions[key] = row
    qc = _table(tables["SRPBS_TS/QC/group_T1w.tsv"], ["bids_name"])
    qc_names = {item["bids_name"] for item in qc}
    if len(qc_names) != len(qc):
        raise ValueError("Duplicate T1 QC record")
    if not images or set(images) != set(sidecars):
        raise ValueError("Expected matched T1 images and sidecars")
    rows = []
    for stem, image in images.items():
        key = image["sub"], image["session"]
        if key not in sessions:
            raise ValueError("T1 image has no matching session")
        session = sessions[key]
        if not re.fullmatch(r"ses-site" + re.escape(session["site"]) + r"(?:d[0-9]+)?", key[1]):
            raise ValueError("Session and site code disagree")
        rows.append(dict(**image, **people[key[0]], day=session["day"], scanner=session["site"],
                         model=session["scanner"], vendor=session["manufacture"], coil=session["coil"],
                         phase=session["phase"], has_qc=stem in qc_names, **sidecars[stem]))
    # TR and TE are acquisition settings, not device IDs. Flag variation for
    # review before processing rather than inferring a hardware swap from it.
    ledger = pd.DataFrame(rows)
    identity = ["model", "vendor", "coil", *_DEVICE]
    # Distinct gzip hashes can represent exactly the same voxels. When two
    # scanner labels share data or a device, do not guess which label is right.
    voxels = ledger.groupby("voxel_sha256")
    if (voxels["sub"].nunique() > 1).any():
        raise ValueError("Duplicate T1 voxels between participants")
    conflicts = defaultdict(set)
    for keys, reason in ((["voxel_sha256"], "shared image"),
                         (["Manufacturer", "DeviceSerialNumber"], "shared device")):
        counts = ledger.groupby(keys)["scanner"].transform("nunique")
        for site in ledger.loc[counts > 1, "scanner"].unique():
            conflicts[site].add(reason)
    independent = ledger[~ledger.scanner.isin(conflicts)]
    panel = select_travelling_t1(independent, list(people), identity=identity)
    excluded = {**panel.excluded, **{s: ", ".join(sorted(v)) for s, v in conflicts.items()}}
    flags = {}
    for site, group in ledger.groupby("scanner"):
        changes = [key for key in _PROTOCOL if group[key].isna().any() or
                   group[key].astype(str).nunique() != 1]
        if changes:
            flags[site] = changes
    if panel.selected.sha256.duplicated().any():
        raise ValueError("Duplicate T1 content in the selected panel")
    report = dict(people=len(people), sessions=len(sessions), t1_images=len(images),
                  unique_voxel_arrays=voxels.ngroups,
                  cross_scanner_arrays=int((voxels.scanner.nunique() > 1).sum()),
                  qc_records=len(qc), qc_without_image=len(qc_names - images.keys()),
                  images_without_qc=len(images.keys() - qc_names),
                  selected_without_qc=int((~panel.selected.has_qc).sum()),
                  selected=len(panel.selected), scanners=sorted(panel.selected.scanner.unique()),
                  excluded=excluded, acquisition_fields_to_review=flags)
    return panel.selected.drop(columns="DeviceSerialNumber"), report


def stage_srpbs(archive, destination):
    """Create a private, non-overwriting T1 panel from the signed-in release.

    Use a private local destination. Returned counts contain no participant
    identifiers. The source archive, selection and scans must not be published.
    """
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Use a fresh private SRPBS output directory")
    with Path(archive).open("rb", buffering=4 * _BUFFER) as source, tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".srpbs-"
    ) as tmp:
        scratch = Path(tmp)
        initial = os.fstat(source.fileno())
        digest = _verify(source)
        selected, report = _panel(*_read_release(source, scratch))
        end = os.fstat(source.fileno())
        if (initial.st_size, initial.st_mtime_ns) != (end.st_size, end.st_mtime_ns):
            raise ValueError("Archive changed during staging")
        result = scratch / "panel"
        scans = result / "scans"
        result.mkdir(mode=0o700)
        scans.mkdir(mode=0o700)
        records = selected.to_dict("records")
        for i, row in enumerate(records):
            image = scratch / row.pop("local")
            row["tag"] = f"t1_{i:04d}"
            row["staged"] = "scans/" + row["tag"] + "_T1w" + "".join(image.suffixes)
            image.rename(result / row["staged"])
        ledger = json.dumps(records, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
        (result / "selection.json").write_bytes(ledger)
        report.update(archive_sha256=digest, release_md5=RELEASE_MD5,
                      selection_sha256=hashlib.sha256(ledger).hexdigest())
        (result / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        result.rename(destination)
    return report


def lock_srpbs_protocols(folder, selection_sha256):
    """Lock complete protocols after reviewing the staged acquisition audit.

    A scanner spanning software versions, sequence types or flip angles
    cannot supply a single calibration. Never select a replacement scan.
    Keep the staged candidates and the analysis ledger separate.
    """
    folder = Path(folder)
    if (folder / "fs").exists():
        raise ValueError("Lock the panel before processing")
    rows = verify_travelling_selection(folder, selection_sha256)
    frame = pd.DataFrame(rows)
    if frame["sub"].nunique() != 9:
        raise ValueError("Expected all nine travellers")
    identity = ["model", "vendor", "coil", "MagneticFieldStrength",
                "SoftwareVersions", "ScanningSequence", "FlipAngle"]
    panel = select_travelling_t1(frame, frame["sub"].unique(), identity=identity)
    sites = sorted(panel.selected.scanner.unique())
    retained = [row for row in rows if row["scanner"] in sites]
    raw = json.dumps(retained, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    with (folder / "locked.json").open("xb") as f:
        f.write(raw)
    return dict(scanners=sites, selected=len(retained), excluded=panel.excluded,
                selection_sha256=selection_sha256, locked_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage_srpbs(args.archive, args.destination), indent=2))
