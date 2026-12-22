"""Inventory public OpenNeuro diffusion studies and representative gradient schemes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import requests

from collect_icv_repeats import seal

GRAPH = "https://openneuro.org/crn/graphql"
BUCKET = "https://s3.amazonaws.com/openneuro.org/"


def request(url, *, payload=None, params=None):
    for delay in (1, 3, 6, None):
        try:
            if payload is not None:
                r = requests.post(url, json=payload, timeout=45)
            else:
                r = requests.get(url, params=params, timeout=45)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if delay is None:
                raise
            time.sleep(delay)


def catalog(folder):
    """Snapshot summaries only. Dataset descriptions are not eligibility evidence."""
    cursor, items, errors = None, {}, []
    while True:
        query = """query Page($cursor: String) {
          datasets(first: 100, after: $cursor) {
            pageInfo { endCursor hasNextPage }
            edges { node { id latestSnapshot {
              tag description { Name }
              summary { modalities secondaryModalities sessions totalFiles }
            } } }
          }
        }"""
        value = json.loads(request(GRAPH, payload=dict(query=query, variables=dict(cursor=cursor))))
        if not (value.get("data") or {}).get("datasets"):
            raise ValueError("Catalog query failed")
        errors.extend(e["message"] for e in value.get("errors", []))
        page = value["data"]["datasets"]
        for entry in page["edges"]:
            if not entry or not entry.get("node"):
                errors.append("Null catalog entry")
                continue
            key = entry["node"]["id"]
            if key in items or not re.fullmatch("ds[0-9]+", key):
                raise ValueError("Unexpected snapshot reference")
            items[key] = entry["node"]["latestSnapshot"]
        print("Public summaries", len(items), flush=True)
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = page["pageInfo"]["endCursor"]
    seal(folder / "catalog_errors.json", errors)
    seal(folder / "catalog.json", items)
    return items


def representative(dataset, *, root_only=False):
    """Examine the first three raw listing pages at most, never infer the other participants."""
    import numpy as np
    from pie.imaging.water_protocol import shell_inventory

    if not re.fullmatch(r"ds[0-9]+", dataset):
        raise ValueError("Invalid dataset accession")
    params = {"prefix": dataset + "/sub-", "list-type": "2", "max-keys": 1000}
    if root_only:
        params.update(prefix=dataset + "/", delimiter="/")
    rows, seen, errors = [], set(), []
    try:
        for _ in range(3):
            response = ET.fromstring(request(BUCKET, params=params))
            for item in response.findall("{*}Contents"):
                name = item.findtext("{*}Key")
                size = int(item.findtext("{*}Size"))
                tag = item.findtext("{*}ETag").strip('"')
                if not name.endswith((".bval", ".bvals")) or tag in seen:
                    continue
                if len(seen) >= 16:
                    break
                seen.add(tag)
                if size > 1000000 or not re.fullmatch(r"[a-zA-Z0-9_./+-]+", name) or ".." in name:
                    errors.append("invalid_object")
                    continue
                try:
                    raw = request(BUCKET + name)
                    if len(raw) != size or hashlib.md5(raw).hexdigest() != tag:
                        raise ValueError("Changed b-values")
                    b = np.array(raw.decode("utf-8-sig").split(), float)
                    rows.append(dict(key=name, digest=hashlib.sha256(raw).hexdigest(),
                                     **shell_inventory(b)))
                except (ValueError, requests.RequestException) as exc:
                    errors.append(type(exc).__name__)
            if seen or response.findtext("{*}IsTruncated") != "true":
                break
            params["continuation-token"] = response.findtext("{*}NextContinuationToken")
    except (ET.ParseError, requests.RequestException) as exc:
        errors.append(type(exc).__name__)
    return dict(samples=rows, errors=errors)


def screen(folder, jobs):
    catalog_file = folder / "catalog.json"
    items = json.loads(catalog_file.read_bytes()) if catalog_file.exists() else catalog(folder)
    keys = []
    for key, release in items.items():
        if not release:
            continue
        modalities = (release.get("summary") or {}).get("secondaryModalities") or []
        name = (release.get("description") or {}).get("Name") or ""
        if "mri_diffusion" in modalities or re.search(
                r"diffusion|\bdwi\b|\bdti\b|\bdmri\b|nigra|parkinson", name, re.I):
            keys.append(key)
    if not keys:
        raise ValueError("No diffusion metadata found")
    print("Screen", len(keys), flush=True)
    cache = folder / "representative"
    cache.mkdir(exist_ok=True)

    def one(key):
        if not re.fullmatch("ds[0-9]+", key):
            raise ValueError("Invalid accession")
        target = cache / (key + ".json")
        if not target.exists():
            seal(target, representative(key))
        return json.loads(target.read_bytes())

    with ThreadPoolExecutor(jobs) as pool:
        records = dict(zip(keys, pool.map(one, keys)))
    seal(folder / "screen.json", records)


def extend(folder, jobs):
    """Probe repeated MRI studies without diffusion tags and inherited b-tables."""
    studies = json.loads((folder / "catalog.json").read_bytes())
    first = json.loads((folder / "screen.json").read_bytes())
    keys = set(first)
    for key, meta in studies.items():
        info = (meta or {}).get("summary") or {}
        if "mri" in (info.get("modalities") or []) and len(info.get("sessions") or []) >= 2:
            keys.add(key)
    cache = folder / "expanded"
    cache.mkdir(exist_ok=True)

    def supplement(key):
        if not re.fullmatch("ds[0-9]+", key):
            raise ValueError("Invalid accession")
        dest = cache / (key + ".json")
        if not dest.exists():
            study = first[key] if key in first else representative(key)
            inherited = representative(key, root_only=True) if not study["samples"] else None
            seal(dest, dict(main=study, inherited=inherited))
        return json.loads(dest.read_bytes())

    keys = sorted(keys)
    print("Expanded screen", len(keys), flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        result = dict(zip(keys, pool.map(supplement, keys)))
    seal(folder / "expanded.json", result)



def summarize(folder):
    """Export study-level counts and table fingerprints without subject paths."""
    def read(stem):
        return json.loads((folder / (stem + ".json")).read_bytes())

    studies, first, expanded = read("catalog"), read("screen"), read("expanded")
    errors = read("catalog_errors")
    if not set(first) <= set(expanded) <= set(studies):
        raise ValueError("Inconsistent catalog snapshots")
    report = {}
    for key, runs in sorted(expanded.items()):
        if key in first and first[key] != runs["main"]:
            raise ValueError("Inconsistent primary screen")
        if runs["main"]["samples"] and runs["inherited"] is not None:
            raise ValueError("Unexpected second inventory")
        tables = (runs["inherited"] or runs["main"])["samples"]
        fields = ("digest", "n", "zeros", "low", "high", "count_candidate")
        report[key] = dict(catalog_tag=studies[key]["tag"], first_pass=key in first,
                           root_checked=runs["inherited"] is not None,
                           errors=sum(len(run["errors"]) for run in runs.values() if run),
                           tables=[{k: table[k] for k in fields} for table in tables])
    tables = [v["tables"] for v in report.values()]
    counts = dict(summaries=len(studies), null_entries=errors.count("Null catalog entry"),
                  catalog_messages=len(errors), studies_probed=len(report), first_pass=len(first),
                  first_pass_tables=sum(len(v["samples"]) for v in first.values()),
                  with_tables=sum(bool(t) for t in tables), table_count=sum(map(len, tables)),
                  root_matches=sum(v["root_checked"] and bool(v["tables"]) for v in report.values()),
                  at_limit=sum(len(t) == 16 for t in tables),
                  both_bands=sum(any(min(r["low"], r["high"]) for r in t) for t in tables),
                  candidate_tables=sum(r["count_candidate"] for t in tables for r in t),
                  probe_errors=sum(v["errors"] for v in report.values()))
    seal(folder / "screen_table.json", report)
    seal(folder / "screen_report.json", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--extend", action="store_true")
    modes.add_argument("--summarize", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.folder)
    elif args.extend:
        extend(args.folder, args.jobs)
    else:
        screen(args.folder, args.jobs)
