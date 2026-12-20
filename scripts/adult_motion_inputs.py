"""Inventory and fetch defaced adult T1 series from the public NCI IDC mirror.

Shapey et al. (2021), VS-SEG v2, TCIA, doi:10.7937/TCIA.9YTJ-5Q73
(CC BY 4.0). Use a private output folder. Index from idc-index-data 26.0.0.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import io
import json
from pathlib import Path
import re
import threading
import xml.etree.ElementTree as ET

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from collect_icv_repeats import seal


INDEX = "776043abf0734ae9e75f3309a78b37658cded0548a317257c02cc80ebd81bde8"
URL = "https://idc-open-data.s3.amazonaws.com/"
SERIES = "t1_fl3d_tra_gk_v1"
INVENTORY = "7755b369feeb68a903e1053e27a42906ef1bd5b88081d1eebfc1127f4de07645"
PLANES = (39, 46, 53, 60, 67, 74, 81)
_LOCAL = threading.local()


def get(key="", **kwargs):
    if not hasattr(_LOCAL, "client"):
        session = requests.Session()
        retry = Retry(total=5, backoff_factor=.5, status_forcelist=[429, 500, 502, 503, 504])
        session.mount("https://", HTTPAdapter(max_retries=retry))
        _LOCAL.client = session
    response = _LOCAL.client.get(URL + key, timeout=(15, 90), **kwargs)
    response.raise_for_status()
    return response.content


def series_index(path):
    import pyarrow.parquet as pq

    if sha256(path.read_bytes()).hexdigest() != INDEX:
        raise ValueError("Unexpected IDC index version")
    frame = pq.read_table(path, filters=[
        ("collection_id", "==", "vestibular_schwannoma_seg"), ("Modality", "==", "MR"),
        ("SeriesDescription", "==", SERIES), ("ManufacturerModelName", "==", "Avanto")
    ]).to_pandas()
    if (len(frame) != 207 or not frame.PatientID.is_unique or not frame.SeriesInstanceUID.is_unique
            or not frame.crdc_series_uuid.is_unique or not frame.instanceCount.eq(120).all()
            or not frame.PatientAge.str.fullmatch(r"\d{3}Y", na=False).all()
            or not frame.PatientAge.str[:3].astype(int).ge(18).all()
            or not frame.license_short_name.eq("CC BY 4.0").all()
            or not frame.aws_bucket.eq("idc-open-data").all()
            or not frame.source_DOI.str.lower().eq("10.7937/tcia.9ytj-5q73").all()):
        raise ValueError("Unexpected adult series selection")
    return frame


def check_header(ds, row):
    if (ds.SeriesInstanceUID != row["uid"] or ds.PatientID != row["patient"]
            or ds.SeriesDescription != SERIES or ds.MRAcquisitionType != "3D"
            or ds.ManufacturerModelName != "Avanto" or float(ds.MagneticFieldStrength) != 1.5
            or (ds.Rows, ds.Columns) != (512, 512) or ds.Modality != "MR"):
        raise ValueError("DICOM identity or acquisition mismatch")
    return dict(agent=str(ds.get("ContrastBolusAgent", "")).strip().upper(),
                phase=str(ds.get("InPlanePhaseEncodingDirection", "")),
                spacing=list(map(float, ds.PixelSpacing)) + [float(ds.SliceThickness)],
                tr=float(ds.RepetitionTime), te=float(ds.EchoTime), sequence=str(ds.SequenceName))


def inspect(record):
    import pydicom

    prefix = record.crdc_series_uuid + "/"
    listing = ET.fromstring(get(params={"list-type": 2, "prefix": prefix}))
    files = {}
    for obj in listing.findall("{*}Contents"):
        key = obj.findtext("{*}Key")
        digest = obj.findtext("{*}ETag").strip('"')
        if (not key.startswith(prefix) or not re.fullmatch(r"[a-f0-9-]+\.dcm", key[len(prefix):])
                or not re.fullmatch("[0-9a-f]{32}", digest)):
            raise ValueError("Unexpected public object")
        files[key] = [int(obj.findtext("{*}Size")), digest]
    if len(files) != 120 or listing.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete series")
    row = dict(patient=record.PatientID, uid=record.SeriesInstanceUID, files=files)
    header = get(min(files), headers={"Range": "bytes=0-12287"})
    ds = pydicom.dcmread(io.BytesIO(header), stop_before_pixels=True)
    row["header"] = check_header(ds, row)
    return row


def plane_number(task):
    import pydicom

    row, key = task
    raw = get(key, headers={"Range": "bytes=0-6143"})
    ds = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True)
    if check_header(ds, row) != row["header"]:
        raise ValueError("Protocol varies within the series")
    return int(ds.InstanceNumber), key


def select(root, pool):
    cohort = read_lock(root / "inventory.json", INVENTORY)
    eligible = [r for r in cohort if r["header"]["agent"] in
                {"DOTAREM", "PROHANCE", "MULTIHANCE"}]
    if len(eligible) != 150 or len({r["patient"] for r in eligible}) != 150:
        raise ValueError("Adult cohort changed")
    cache = root / "planes"
    cache.mkdir(exist_ok=True, mode=0o700)
    result = {}
    for row in eligible:
        tag = sha256(("PIE/VS-SEG/v1/" + row["patient"]).encode()).hexdigest()
        path = cache / (tag + ".json")
        if not path.exists():
            pairs = list(pool.map(plane_number, [(row, k) for k in row["files"]]))
            with path.open("x") as stream:
                json.dump(pairs, stream)
        pairs = json.loads(path.read_bytes())
        if (sorted(n for n, _ in pairs) != list(range(1, 121))
                or sorted(k for _, k in pairs) != sorted(row["files"])):
            raise ValueError("Ambiguous instance numbering")
        subset = {k: row["files"][k] for n, k in pairs if n in PLANES}
        result[tag] = dict(row, files=subset)
        print(len(result), "series mapped", flush=True)
    return {k: dict(result[k], split="calibration" if i < 60 else "test")
            for i, k in enumerate(sorted(result))}


def download(task):
    folder, key, (size, digest) = task
    path = folder / key.split("/")[1]
    raw = path.read_bytes() if path.exists() else get(key)
    if len(raw) != size or md5(raw).hexdigest() != digest:
        raise ValueError("Content differs from the public manifest")
    if not path.exists():
        tmp = path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(path)


def read_lock(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Study record has changed")
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("inspect", "select", "fetch"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--selection-sha")
    args = parser.parse_args()
    root = args.root
    with ThreadPoolExecutor(args.jobs) as pool:
        if args.stage == "inspect":
            records = series_index(root / "idc.parquet").itertuples()
            rows = list(pool.map(inspect, records))
            seal(root / "inventory.json", rows)
            print(Counter(str(r["header"]) for r in rows).most_common(6))
        elif args.stage == "select":
            seal(root / "selection.json", select(root, pool))
        else:
            rows = read_lock(root / "selection.json", args.selection_sha)
            for i, (tag, row) in enumerate(sorted(rows.items()), 1):
                if not re.fullmatch("[0-9a-f]{64}", tag):
                    raise ValueError("Invalid study key")
                folder = root / "dicom" / tag
                folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                list(pool.map(download, [(folder, k, v) for k, v in row["files"].items()]))
                print(i, "series verified", flush=True)


if __name__ == "__main__":
    main()
