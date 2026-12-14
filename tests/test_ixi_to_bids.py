"""IXI archive -> BIDS folder (scripts/ixi_to_bids.py) on a fake archive: no real image, value or identifier."""
import hashlib
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
spec = importlib.util.spec_from_file_location("ixi_to_bids", SCRIPTS / "ixi_to_bids.py")
ib = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ib
spec.loader.exec_module(ib)

MEMBERS = {"IXI902-Guys-0828-T1.nii.gz": b"guys-902", "IXI912-HH-1211-T1.nii.gz": b"hh-912", "IXI913-HH-1212-T2.nii.gz": b"not a T1",
           "IXI920-IOP-0001-T1.nii.gz": b"iop-920", "IXI921-Guys-0002-T1.nii.gz": b"too young", "IXI922-Guys-0003-T1.nii.gz": b"no age",
           "IXI923-HH-0004-T1.nii.gz": b"no sex", "notes.txt": b"x"}
SHEET = pd.DataFrame({"IXI_ID": [902.0, 902.0, 912.0, 920.0, 921.0, 922.0, 923.0, 999.0],
                      "SEX_ID (1=m, 2=f)": [1.0, 1.0, 2.0, 2.0, 1.0, 2.0, None, 1.0],
                      "AGE": [61.5, 77.0, 50.0, 80.25, 49.99, None, 66.0, 70.0]})          # 902 twice: the first row counts


@pytest.fixture()
def archive(tmp_path):
    tar = tmp_path / "fake.tar"
    with tarfile.open(tar, "w") as tf:
        for name, blob in MEMBERS.items():
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tf.addfile(info, io.BytesIO(blob))
    SHEET.to_csv(tmp_path / "sheet.csv", index=False)
    return tar, tmp_path / "sheet.csv"


def test_demographics_keeps_the_first_row_of_a_repeated_id_and_needs_an_age(archive):
    d = ib.demographics(archive[1])
    assert list(d["IXI_ID"]) == ["IXI902", "IXI912", "IXI920", "IXI921", "IXI923", "IXI999"]
    assert d.set_index("IXI_ID").loc["IXI902", "age"] == 61.5 and list(d["sex"])[:3] == ["M", "F", "F"] and d["sex"].isna().sum() == 1


def test_select_applies_the_rule_and_counts_the_flow(archive):
    sel, flow = ib.select(list(MEMBERS), ib.demographics(archive[1]))
    assert list(sel["IXI_ID"]) == ["IXI902", "IXI912", "IXI920"] and list(sel["site"]) == ["Guys", "HH", "IOP"]
    assert flow == {"t1_files": 6, "participants_with_t1": 6, "with_age": 5, "with_age_and_sex": 4, "selected": 3,
                    "selected_by_site": {"Guys": 1, "HH": 1, "IOP": 1}}
    assert ib.select(list(MEMBERS), ib.demographics(archive[1]), age_min=62)[1]["selected"] == 1


def test_build_writes_a_bids_folder_pie_reads(archive, tmp_path):
    from pie.imaging.index import bids_metadata, index_bids

    out = tmp_path / "data" / "ixi"
    flow = ib.build(*archive, out, expect_sha256=None)
    assert flow["selected"] == 3
    img = out / "sub-IXI920" / "anat" / "sub-IXI920_T1w.nii.gz"
    assert img.read_bytes() == b"iop-920" and not (out / "sub-IXI921").exists() and not (out / "sub-IXI913").exists()
    side = json.loads(img.with_name("sub-IXI920_T1w.json").read_text())
    assert side == ib.SITES["IOP"] and side["MagneticFieldStrength"] == 1.5 and "GE" in side["Manufacturer"]
    part = pd.read_csv(out / "participants.tsv", sep="\t")
    assert list(part.columns) == ["participant_id", "age", "sex", "group", "site"] and list(part["participant_id"]) == ["sub-IXI902", "sub-IXI912", "sub-IXI920"]
    assert list(part["age"]) == [61.5, 50.0, 80.25] and list(part["sex"]) == ["M", "F", "F"] and set(part["group"]) == {"control"}
    man = pd.read_csv(out.with_name("ixi.manifest.csv")).set_index("participant_id")
    assert man.loc["sub-IXI902", "sha256"] == hashlib.sha256(b"guys-902").hexdigest() and man.loc["sub-IXI902", "bytes"] == 8
    assert json.loads((out / "dataset_description.json").read_text())["License"] == "CC BY-SA 3.0"
    idx = pd.DataFrame(index_bids(out))
    assert len(idx) == 3 and set(idx["cohort"]) == {"BIDS:ixi"} and set(idx["participant_id"]) == {"IXI902", "IXI912", "IXI920"}
    assert bids_metadata(out / "sub-IXI912" / "anat" / "sub-IXI912_T1w.nii.gz", out)["MagneticFieldStrength"] == 3.0


def test_build_refuses_another_archive_and_a_folder_in_use(archive, tmp_path):
    with pytest.raises(SystemExit, match="sha256"):
        ib.build(*archive, tmp_path / "a")                                  # the fake tar is not IXI-T1.tar
    out = tmp_path / "b"
    ib.build(*archive, out, expect_sha256=hashlib.sha256(archive[0].read_bytes()).hexdigest())
    with pytest.raises(SystemExit, match="not empty"):
        ib.build(*archive, out, expect_sha256=None)
