"""Fetch the pinned DWI acquisition study inputs serially. Never extract archive paths."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

from external_open_inputs import BASE, checked, listing

# Public links from https://www.massive-data.org/ (unsorted data).
ARCHIVES = [["bmatfiles-all.zip","1JE9lR6rifktxEGhFN3ONFKAre-epL2S9",1253713,"2eb752332a4bc0d0bfad37d6f62d419a6035c766a69f82c5155c7430514bd22d"],
            ["noise.zip","1cS-N78_m1rFXPyaQI_ozQfd5mK-A9Qo0",43603143,"f1a5f395743c6bff2bd8acdc2d8cc33e6b773d88e9334313f52784ffe5e58051"],
            ["DTIraw.zip","1rBAigBzTyBHGYy3Y2tTCfod5qEafVAIK",2997930357,"67fb92781c245cf5c86fb8481b27906752f2ca8b1fe2ab897e15c6668ad5e68b"]]
COHORT = "ds004332"
RAW = "ds002087"


def inventory():
    rows = {}
    for study in (COHORT, RAW):
        files = listing(study)
        desc = study + "/dataset_description.json"
        if json.loads(checked(desc, files[desc]))["License"] != "CC0":
            raise ValueError("License changed")
        selected = [desc, study + "/README"]
        if study == RAW:
            selected.extend(k for k in files if k.startswith(RAW + "/sub-01/dwi/")
                            and k.endswith((".nii.gz", ".bval", ".bvec")))
        else:
            selected.extend(k for k in files if k.endswith("desc-ADC_dwi.json"))
            selected.append(study + "/source/ScanEndTimes_DIFF_07_30.txt")
            people = {k.split("/")[3] for k in selected if k.endswith("ADC_dwi.json")}
            selected.extend(k for k in files if k.startswith(study + "/source/")
                            and k.split("/")[2] in people and k.endswith(("_TIM.tst", "_POA.tsp")))
        for k in selected:
            if ".." in k.split("/") or "\\" in k or "-" in files[k][1]:
                raise ValueError("Unexpected key or multipart digest")
            rows[k] = [BASE+k, *files[k]]
    for name, fid, size, digest in ARCHIVES:
        url = "https://drive.usercontent.google.com/download?export=download&confirm=t&id=" + fid
        rows[name] = [url, size, digest]
    return rows


def verify(path, size, digest):
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as file:
        for part in iter(lambda: file.read(1048576), b""):
            md5.update(part)
            sha.update(part)
    if path.stat().st_size != size or digest != (sha if len(digest) == 64 else md5).hexdigest():
        raise ValueError(f"Changed source {path.name}")
    return sha.hexdigest()


def fetch(path, url, size, digest):
    if path.exists():
        return verify(path, size, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset == size:
            break
        try:
            with requests.get(url, headers={"Range": f"bytes={offset}-"} if offset else {},
                              stream=True, timeout=90) as r:
                r.raise_for_status()
                if r.status_code == 206 and not r.headers["Content-Range"].startswith(f"bytes {offset}-"):
                    raise ValueError("Range mismatch")
                if r.status_code == 200:
                    offset = 0
                start = time.monotonic()
                count = 0
                with tmp.open("ab" if offset else "wb") as out:
                    for part in r.iter_content(262144):
                        count += len(part)
                        if count + offset > size:
                            raise ValueError("Oversized archive")
                        out.write(part)
                        time.sleep(max(0, count/(5*1024**2) - (time.monotonic()-start)))
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    h = verify(tmp, size, digest)
    tmp.rename(path)
    return h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--inventory-only", action="store_true")
    args = p.parse_args()
    rows = inventory()
    raw = json.dumps(rows, sort_keys=True, indent=2) + "\n"
    if args.manifest.exists():
        if args.manifest.read_text() != raw:
            raise ValueError("Public inventory changed")
    else:
        with args.manifest.open("x") as f:
            f.write(raw)
    print(len(rows), sum(r[1] for r in rows.values()), hashlib.sha256(raw.encode()).hexdigest(), flush=True)
    if not args.inventory_only:
        for i, name in enumerate(sorted(rows, key=lambda k: (rows[k][1], k))):
            h = fetch(args.directory/name, *rows[name])
            print(i+1, rows[name][1], h, flush=True)


if __name__ == "__main__":
    main()
