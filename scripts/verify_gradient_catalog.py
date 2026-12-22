"""Enumerate original public b-value tables beyond representative listing limits."""
import argparse
from collections import defaultdict
import hashlib
import http.client
import json
from pathlib import Path
import re
import time
from urllib.parse import quote, urlencode
import xml.etree.ElementTree as ET

from verify_split_dwi import EXTENDED, LISTINGS, bands

LOCK = "7c79917e8ed6209f39a170aca9efa614bf0a02840489bf802edf328e42726f2f"


class Reader:
    """Serial, bounded reads of public metadata. Do not retrieve scans."""

    def __init__(self):
        self.connection = http.client.HTTPSConnection("s3.amazonaws.com", timeout=40)

    def get(self, suffix):
        for wait in (1, 3, 9, None):
            try:
                self.connection.request("GET", "/openneuro.org/" + suffix)
                response = self.connection.getresponse()
                if response.status != 200:
                    raise OSError(response.status)
                raw = response.read(4000001)
                if len(raw) > 4000000:
                    raise ValueError("Unexpected metadata size")
                return raw
            except (OSError, http.client.HTTPException):
                self.connection.close()
                if wait is None:
                    raise
                time.sleep(wait)

    def inventory(self, study):
        records = {}
        params = {"prefix": study + "/", "list-type": "2"}
        while True:
            root = ET.fromstring(self.get("?" + urlencode(params)))
            for entry in root.findall("{*}Contents"):
                key = entry.findtext("{*}Key")
                if (key.startswith(study + "/sub-") or key.count("/") == 1) and key.lower().endswith(
                        (".bval", ".bvals")):
                    records[key] = [int(entry.findtext("{*}Size")), entry.findtext("{*}ETag").strip('"')]
            if root.findtext("{*}IsTruncated") == "false":
                break
            params["continuation-token"] = root.findtext("{*}NextContinuationToken")
        return records

    def table(self, key, spec, folder, replay):
        size, digest = spec
        if not re.fullmatch("[0-9a-f]{32}", digest) or size > 1000000:
            raise ValueError("Unknown table identifier")
        file = folder / (digest + ".bval")
        if replay and not file.exists():
            raise FileNotFoundError("No saved table")
        data = file.read_bytes() if file.exists() else self.get(quote(key))
        if len(data) != size or hashlib.md5(data).hexdigest() != digest:
            raise ValueError("Changed gradient table")
        if not file.exists():
            file.write_bytes(data)
        return bands(data)


def summarize(rows):
    """Return leads at the file and session levels without combining counts."""
    sessions = defaultdict(lambda: [0, 0, 0])
    selected, both = 0, 0
    for key, counts in rows.items():
        n, low, high = counts
        selected += int(n >= 2 and min(low, high) >= 32)
        both += int(min(low, high) > 0)
        path = key.split("/")
        if len(path) < 3 or "_acq-spherical" in key:
            continue
        tag = (path[1], path[2] if path[2].startswith("ses-") else "")
        sessions[tag] = [max(a, b) for a, b in zip(sessions[tag], counts)]
    return dict(read=len(rows), both=both, count_floor=selected,
                sessions_both=sum(min(r[1:]) > 0 for r in sessions.values()),
                session_floor=sum(min(r[1:]) >= 32 for r in sessions.values()),
                low_max=max((r[1] for r in rows.values()), default=0),
                high_max=max((r[2] for r in rows.values()), default=0))


def run(out, screen, replay=False):
    if hashlib.sha256(screen.read_bytes()).hexdigest() != LOCK:
        raise ValueError("Initial screen changed")
    known = {k for k, t in json.loads(screen.read_bytes()).items() if t["tables"]}
    roster = sorted(known-set(LISTINGS)-set(EXTENDED))
    if len(roster) != 134 or "ds008695" in known:
        raise ValueError("Unexpected study coverage")
    root = out / "gradients"
    root.mkdir(exist_ok=True, parents=True)
    reader = Reader()
    results = {}
    for i, study in enumerate(["ds008695", *roster]):
        if not re.fullmatch(r"ds\d+", study):
            raise ValueError("Invalid accession")
        path = root / (study + ".json")
        if not path.exists() and not replay:
            path.write_text(json.dumps(reader.inventory(study), sort_keys=True))
        files = json.loads(path.read_bytes())
        rows = {}
        invalid = []
        for name, spec in files.items():
            try:
                rows[name] = reader.table(name, spec, root, replay)
            except ValueError:
                invalid.append(name)
        record = summarize(rows)
        results[study] = dict(record, files=len(files), invalid=len(invalid),
                              inventory=hashlib.sha256(path.read_bytes()).hexdigest())
        print(i+1, study, len(rows), len(invalid), record["count_floor"], record["session_floor"], flush=True)
    reader.connection.close()
    file = out / "inventory.json"
    raw = (json.dumps(results, sort_keys=True)+"\n").encode()
    if file.exists() and file.read_bytes() != raw:
        raise ValueError("Saved audit differs")
    if not file.exists():
        file.write_bytes(raw)
    print(file.name, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("screen", type=Path)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
