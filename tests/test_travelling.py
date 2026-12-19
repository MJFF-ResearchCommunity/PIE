"""Synthetic examples only. No images or metadata from the restricted archive."""
import hashlib
import gzip
import io
import json
import tarfile

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from pie.imaging import srpbs
from pie.imaging.travelling import select_travelling_t1


def test_travelling_order_is_outcome_blind():
    frame = pd.DataFrame([
        dict(sub=p, scanner=s, file=f"{p}/{s}/{p}-{s}-{f}", day=d, model=s,
             qc_pass=f != "a")
        for p in ("x", "y", "z") for s in ("A", "B", "C", "D", "E", "F", "G")
        for d, f in (("10", "r"), ("2", "z"), ("2", "a"))
        if (p, s) != ("y", "D")
    ]).sample(frac=1, random_state=8)
    frame.loc[(frame.scanner == "E") & (frame["sub"] == "y"), "model"] = "new"
    frame.loc[frame.scanner == "F", "day"] = "unknown"
    frame.loc[frame.scanner == "G", "model"] = None
    frame.index = [0] * len(frame)
    res = select_travelling_t1(frame, list("xyz"), identity=["model"])
    assert len(res.selected) == 9
    assert not res.selected.qc_pass.any()
    assert set(res.selected.scanner) == set("ABC")
    assert res.excluded == {"D": "incomplete roster", "E": "identity or protocol changed",
                            "F": "ambiguous day", "G": "unknown identity"}
    with pytest.raises(ValueError, match="Too few"):
        select_travelling_t1(frame, list("xyz"), identity=["model"], minimum_scanners=4)
    with pytest.raises(ValueError, match="roster"):
        select_travelling_t1(frame, list("xyza"), identity=["model"])
    with pytest.raises(ValueError, match="Repeated"):
        select_travelling_t1(pd.concat([frame, frame]), list("xyz"), identity=["model"])


def _release(tmp_path, monkeypatch, *, error=None):
    archive = tmp_path / "example.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        def put(path, value):
            b = value.encode("utf8") if isinstance(value, str) else value
            member = tarfile.TarInfo("SRPBS_TS/" + path)
            member.size = len(b)
            tar.addfile(member, io.BytesIO(b))

        put("sourcedata/participants.tsv", "participant_id\tage\tsex\n" +
            "".join(f"sub-{i}\t{20+i}\tM\n" for i in range(9)))
        qc = ["bids_name\tcjv"]
        for person in range(9):
            sub = f"sub-{person}"
            base = "sourcedata/" + sub + "/"
            sessions = ["session_id\tsite\tday\tphase\tmanufacture\tcoil\tscanner"]
            for site, day in (("A", 2), ("A", 1), ("B", 1), ("C", 1), ("D", 1)):
                ses = f"ses-site{site}d{day}"
                sessions.append(f"{ses}\t{site}\t{day}\tPA\tSI\t32\tmodel")
                if site == "D" and person == 3:
                    continue
                stem = sub + "_" + ses + "_T1w"
                path = base + ses + "/anat/" + stem
                header = dict(Manufacturer="Siemens", ManufacturersModelName="model",
                              DeviceSerialNumber="sensitive-" + site, MagneticFieldStrength=3,
                              RepetitionTime=2, EchoTime=0.01, FlipAngle=8,
                              SoftwareVersions="stable", ScanningSequence="GR")
                if site == "B" and person == 1:
                    header["EchoTime"] = 0.010001
                if error == "change" and site == "B" and person == 2:
                    header["DeviceSerialNumber"] = "different"
                if error != "missing" or person != 2:
                    put(path + ".json", json.dumps(header))
                value = 0 if error == "dupe" else 100 * person + 2 * ord(site) + day
                image = nib.Nifti1Image(np.full((2, 2, 2), value, dtype=np.int16), np.eye(4))
                image.header["descrip"] = stem.encode()
                put(path + ".nii.gz", gzip.compress(image.to_bytes()))
                if site != "C":
                    qc.append(stem + "\t0.12")
            put(base + sub + "_sessions.tsv", "\n".join(sessions))
        put("QC/group_T1w.tsv", "\n".join(qc))
        put("sourcedata/sub-1/ses-siteBd1/func/irrelevant_bold.nii.gz", "ignore")
        if error == "unsafe":
            put("../forbidden", "unsafe")
    digest = hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
    monkeypatch.setattr(srpbs, "RELEASE_MD5", digest)
    return archive


def test_stage_srpbs(tmp_path, monkeypatch):
    archive = _release(tmp_path, monkeypatch)
    dest = tmp_path / "panel"
    report = srpbs.stage_srpbs(archive, dest)
    assert report["selected"] == 27
    assert report["t1_images"] == 44
    assert report["unique_voxel_arrays"] == 44
    assert report["selected_without_qc"] == 9
    assert report["excluded"] == {"D": "incomplete roster"}
    assert report["acquisition_fields_to_review"] == {"B": ["EchoTime"]}
    assert report["archive_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    ledger = (dest / "selection.json").read_bytes()
    assert report["selection_sha256"] == hashlib.sha256(ledger).hexdigest()
    lock = srpbs.lock_srpbs_protocols(dest, report["selection_sha256"])
    assert lock["selected"] == 27 and lock["scanners"] == ["A", "B", "C"]
    assert lock["locked_sha256"] == hashlib.sha256((dest / "locked.json").read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        srpbs.lock_srpbs_protocols(dest, report["selection_sha256"])
    assert b"sensitive-" not in ledger and "sub-" not in json.dumps(report)
    assert len(list((dest / "scans").iterdir())) == 27
    assert [r["day"] for r in json.loads(ledger)] == [1] * 27
    for r in json.loads(ledger):
        assert hashlib.sha256((dest / r["staged"]).read_bytes()).hexdigest() == r["sha256"]
    with pytest.raises(FileExistsError):
        srpbs.stage_srpbs(archive, dest)
    with pytest.raises(ValueError, match="checksum"):
        archive.write_bytes(archive.read_bytes()[:-2])
        srpbs.stage_srpbs(archive, tmp_path / "incomplete")


@pytest.mark.parametrize("error,reason", [("change", "Too few"), ("missing", "sidecars"),
                                           ("dupe", "Duplicate"), ("unsafe", "Unsafe")])
def test_staging_stops_on_ambiguous_inputs(error, reason, tmp_path, monkeypatch):
    archive = _release(tmp_path, monkeypatch, error=error)
    with pytest.raises(ValueError, match=reason):
        srpbs.stage_srpbs(archive, tmp_path / "panel")
    assert list(tmp_path.iterdir()) == [archive]


def test_selection_lock_and_no_replacement(tmp_path, monkeypatch):
    from pie.imaging import fastsurfer, manifest
    from pie.imaging.travelling import verify_travelling_selection, travelling_volumes

    folder = tmp_path / "panel"
    sha = srpbs.stage_srpbs(_release(tmp_path, monkeypatch), folder)["selection_sha256"]
    rows = verify_travelling_selection(folder, sha)
    assert len(rows) == 27
    with pytest.raises(ValueError, match="locked selection"):
        verify_travelling_selection(folder, "0" * 64)
    for r in rows[:3]:
        path = folder / "fs" / r["tag"] / fastsurfer.STATS_FILE
        path.parent.mkdir(parents=True)
        path.touch()
    parsed = {k.removeprefix("vol_"): 100 for k in manifest.T1_NONEMPTY_VOLUMES}
    parsed["BrainSegVol"] = 900000
    monkeypatch.setattr(fastsurfer, "parse_stats", lambda p: {
        **parsed, "Left_Pallidum": 0 if rows[1]["tag"] in p.parts else 100})
    monkeypatch.setattr(fastsurfer, "valid_etiv", lambda p:
                        float("nan") if rows[2]["tag"] in p.parts else 1200000)
    df = travelling_volumes(folder, sha, manifest.T1_NONEMPTY_VOLUMES)
    assert len(df) == len(rows)
    assert df.qc_pass.sum() == 1
    assert df.qc_reason.tolist()[:4] == ["passed", "T1 QC", "invalid eTIV", "missing statistics"]
    (folder / rows[1]["staged"]).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="image checksum"):
        travelling_volumes(folder, sha, manifest.T1_NONEMPTY_VOLUMES)


def test_shared_voxels_and_shared_hardware_are_not_independent(tmp_path, monkeypatch):
    import copy
    archive = _release(tmp_path, monkeypatch)
    with archive.open("rb") as f:
        tables, images, headers = srpbs._read_release(f, tmp_path)
    a = "sub-0_ses-siteAd1_T1w"
    b = "sub-0_ses-siteBd1_T1w"
    clone = copy.deepcopy(images)
    clone[a]["voxel_sha256"] = clone[b]["voxel_sha256"]
    assert clone[a]["sha256"] != clone[b]["sha256"]
    with pytest.raises(ValueError, match="Too few"):
        srpbs._panel(tables, clone, headers)
    headers[a]["DeviceSerialNumber"] = headers[b]["DeviceSerialNumber"]
    with pytest.raises(ValueError, match="Too few"):
        srpbs._panel(tables, images, headers)


def test_protocol_change_prevents_single_calibration(tmp_path, monkeypatch):
    folder = tmp_path / "panel"
    srpbs.stage_srpbs(_release(tmp_path, monkeypatch), folder)
    path = folder / "selection.json"
    rows = json.loads(path.read_bytes())
    rows[0]["SoftwareVersions"] = "upgrade"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Too few"):
        srpbs.lock_srpbs_protocols(folder, hashlib.sha256(path.read_bytes()).hexdigest())
    assert not (folder / "locked.json").exists()
