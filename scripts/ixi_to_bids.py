"""IXI's T1 archive as a BIDS folder that PIE's own commands read (documentation/preregistration_pooling_open.md).

IXI (https://brain-development.org/ixi-dataset/, CC BY-SA 3.0) ships one tar of NIfTI files named
``IXI<id>-<site>-<nnnn>-T1.nii.gz`` and a demographics sheet. For every participant the pre-registered rule selects
(a T1 in the archive, an age of ``--age-min`` or more and a recorded sex) this writes
``sub-IXI<id>/anat/sub-IXI<id>_T1w.nii.gz``, a sidecar with the site's scanner as IXI documents it, and
``participants.tsv`` (``participant_id``, ``age``, ``sex``, ``group`` = control, ``site``). The images are copied
byte for byte; ``<out>.manifest.csv`` lists each with its size and sha256.

    python scripts/ixi_to_bids.py --tar IXI-T1.tar --demographics IXI.csv --out <dir>/ixi

``--demographics`` is IXI.xls (needs xlrd) or a CSV of its first sheet with the same header row.
"""
import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

import pandas as pd

TAR_SHA256 = "56bbe911fbe967f7d1b830a552995263bdba281e0a6eb78e62f1c38d88a946a9"   # IXI-T1.tar, recorded 15 Oct 2026
AGE_MIN = 50.0
T1 = re.compile(r"^(?:.*/)?(IXI\d{3})-(Guys|HH|IOP)-\d{4}-T1\.nii\.gz$")
SITES = {   # https://brain-development.org/ixi-dataset/: the three London sites and their systems
    "Guys": {"Manufacturer": "Philips Medical Systems", "MagneticFieldStrength": 1.5, "InstitutionName": "Guy's Hospital, London"},
    "HH": {"Manufacturer": "Philips Medical Systems", "MagneticFieldStrength": 3.0, "InstitutionName": "Hammersmith Hospital, London"},
    "IOP": {"Manufacturer": "GE MEDICAL SYSTEMS", "MagneticFieldStrength": 1.5, "InstitutionName": "Institute of Psychiatry, London"},
}
DESCRIPTION = {"Name": "IXI T1 (participants selected for PIE's pooling test)", "BIDSVersion": "1.8.0", "DatasetType": "raw",
               "License": "CC BY-SA 3.0", "ReferencesAndLinks": ["https://brain-development.org/ixi-dataset/"]}


def demographics(path):
    """``IXI_ID`` (IXI###), ``age`` and ``sex`` (M/F) per participant with a recorded age: the sheet's first row for
    an id that appears more than once (the rule of the 15 Oct 2026 use of IXI)."""
    path = Path(path)
    d = pd.read_excel(path) if path.suffix.lower() == ".xls" else pd.read_csv(path)
    sex = pd.to_numeric(d["SEX_ID (1=m, 2=f)"], errors="coerce").map({1: "M", 2: "F"})
    d = pd.DataFrame({"IXI_ID": d["IXI_ID"].map(lambda i: f"IXI{int(float(i)):03d}"), "age": pd.to_numeric(d["AGE"], errors="coerce"), "sex": sex})
    return d.dropna(subset=["age"]).drop_duplicates("IXI_ID").reset_index(drop=True)


def select(members, demo, age_min=AGE_MIN):
    """The tar members to convert: one T1 per participant aged ``age_min`` or more with a recorded sex. Returns the
    table (``IXI_ID``, ``site``, ``member``, ``age``, ``sex``) and the flow as counts."""
    rows = [(m[1], m[2], name) for name in sorted(members) if (m := T1.match(name))]
    t = pd.DataFrame(rows, columns=["IXI_ID", "site", "member"])
    flow = {"t1_files": int(len(t)), "participants_with_t1": int(t["IXI_ID"].nunique())}
    t = t.drop_duplicates("IXI_ID").merge(demo, on="IXI_ID", how="left")
    flow["with_age"] = int(t["age"].notna().sum())
    t = t[t["age"].notna() & t["sex"].notna()]
    flow["with_age_and_sex"] = int(len(t))
    t = t[t["age"] >= age_min].reset_index(drop=True)
    flow["selected"] = int(len(t))
    flow["selected_by_site"] = {k: int(v) for k, v in t["site"].value_counts().sort_index().items()}
    return t, flow


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blob := f.read(chunk):
            h.update(blob)
    return h.hexdigest()


def build(tar, demo_path, out, age_min=AGE_MIN, expect_sha256=TAR_SHA256):
    """Write the BIDS folder ``out`` from the tar. The tar's sha256 is checked first unless ``expect_sha256`` is None."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    if expect_sha256 and (got := sha256_file(tar)) != expect_sha256:
        raise SystemExit(f"{tar}: sha256 {got} is not the recorded {expect_sha256}")
    with tarfile.open(tar) as tf:
        sel, flow = select([m.name for m in tf.getmembers() if m.isfile()], demographics(demo_path), age_min)
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for r in sel.itertuples():
            sub = f"sub-{r.IXI_ID}"
            anat = out / sub / "anat"
            anat.mkdir(parents=True)
            blob = tf.extractfile(r.member).read()
            (anat / f"{sub}_T1w.nii.gz").write_bytes(blob)
            (anat / f"{sub}_T1w.json").write_text(json.dumps(SITES[r.site], indent=1))
            rows.append({"participant_id": sub, "member": r.member, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()})
    part = pd.DataFrame({"participant_id": "sub-" + sel["IXI_ID"], "age": sel["age"], "sex": sel["sex"], "group": "control", "site": sel["site"]})
    part.to_csv(out / "participants.tsv", sep="\t", index=False)
    (out / "dataset_description.json").write_text(json.dumps(DESCRIPTION, indent=1))
    pd.DataFrame(rows).to_csv(out.with_name(out.name + ".manifest.csv"), index=False)
    return flow


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tar", required=True)
    ap.add_argument("--demographics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--age-min", type=float, default=AGE_MIN)
    a = ap.parse_args(argv)
    flow = build(a.tar, a.demographics, a.out, a.age_min)
    print(json.dumps(flow))
    return flow


if __name__ == "__main__":
    main()
