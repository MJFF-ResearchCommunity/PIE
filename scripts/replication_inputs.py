"""Materialize the four registered public file lists, verifying bytes and S3 tags."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
from urllib.parse import quote, urlencode
from xml.etree import ElementTree

from external_open_inputs import BASE, get, listing

BNU = "https://s3.amazonaws.com/fcp-indi/"
PINS = {
    "bnu": "f98e45da7d6ddad0f617e67c60dafc94c3c8d45b2014c78230fd733c10a726ea",
    "on": "ae0dee671e0b8164d724973120e7d821f2c72dd5b62f78cda38b1282bbc4cb38",
    "rest": "195901555534d2a3c37b4e02f564b7ae2db713a70b04af3a9d26539c4b4aae5a",
    "nm": "ce7d201a2adf4efb716540f7a7ef7d3f4d26a268008a05e5aeff029f8577d035",
}


def inventory(study):
    if study == "bnu":
        params = {"prefix": "data/Projects/CORR/RawData/BNU_1/", "list-type": "2"}
        doc = ElementTree.fromstring(get(BNU + "?" + urlencode(params)))
        if doc.findtext("{*}IsTruncated") != "false":
            raise ValueError("Changed BNU listing")
        return {e.findtext("{*}Key"): [int(e.findtext("{*}Size")), e.findtext("{*}ETag").strip('"')]
                for e in doc.findall("{*}Contents") if "/dti_1/dti." in e.findtext("{*}Key")}
    if study == "nm":
        return {k: v for k, v in listing("ds001242").items() if "melanin" in k}
    if study == "rest":
        items = listing("ds007637/derivatives/xcp_d-single-echo")
        return {k: v for k, v in items.items()
                if k.endswith("xcp_d-single-echo/dataset_description.json")
                or (("4S156" in k or "4S456" in k)
                    and (k.endswith("dseg.tsv") or ("task-rest" in k and k.endswith(("timeseries.tsv", "relmat.tsv")))))}
    if study != "on":
        raise ValueError("Unknown dataset")
    items = listing("ds004712")
    repeats = {(k.split("/")[1], k.split("/")[2][:-3]) for k in items
               if k.endswith("AP_dwi.bval") and k.split("/")[2].endswith("002")}
    return {k: v for k, v in items.items() if k.endswith(("_dir-AP_dwi.bval", "_dir-AP_dwi.bvec", "_dir-AP_dwi.nii.gz"))
            and k.split("/")[2].endswith(("001", "002"))
            and (k.split("/")[1], k.split("/")[2][:-3]) in repeats}


def tag(data, multipart):
    if not multipart:
        return md5(data).hexdigest()
    chunks = [md5(data[i:i + 8388608]).digest() for i in range(0, len(data), 8388608)]
    return md5(b"".join(chunks)).hexdigest() + "-" + str(len(chunks))


def materialize(root, study, *, verify_only=False):
    manifest = root / f"manifest-{study}.json"
    raw = manifest.read_bytes() if manifest.exists() else json.dumps(inventory(study), sort_keys=True).encode()
    if sha256(raw).hexdigest() != PINS[study]:
        raise ValueError("Source inventory differs from the registration")
    if not manifest.exists():
        manifest.write_bytes(raw)
    jobs = [(k, v) for k, v in json.loads(raw).items() if study != "nm" or "_run-" in k]

    def fetch(job):
        key, (size, checksum) = job
        dest = root / key
        if not dest.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid local destination")
        existing = dest.exists()
        if verify_only and not existing:
            raise FileNotFoundError("Missing study object")
        data = dest.read_bytes() if existing else get((BNU if study == "bnu" else BASE) + quote(key))
        if len(data) != size or tag(data, "-" in checksum) != checksum:
            raise ValueError("Size or S3 tag mismatch")
        if not existing:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, jobs))
    return len(jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=PINS)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    print(args.study, materialize(args.root, args.study, verify_only=args.verify_only), "verified")
