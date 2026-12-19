"""Outcome-blind selection of T1 scans for paired scanner comparisons.

The acquisition ledger is built before segmentation. A scanner key identifies
a specific instrument at one site, not just a vendor or a scanner model.
Keep the returned table and any source identifiers inside the study workspace.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TravellingPanel:
    selected: pd.DataFrame
    excluded: dict


def select_travelling_t1(acquisitions, participants, *, identity, minimum_scanners=3):
    """Choose the largest complete, stable scanner set for a fixed roster.

    Each row represents an available structural scan. Required columns are
    sub, scanner, day, file and one or more caller-specified identity fields
    (e.g. scanner model and coil). Use BIDS paths with unique basenames
    within each participant/scanner. No QC value is used for selection.
    Incomplete scanners are excluded, never incomplete participants. Missing
    or inconsistent identity or ordering information invalidates that scanner.
    """
    if isinstance(identity, str) or isinstance(participants, str):
        raise ValueError("Pass a roster and a sequence of identity columns")
    identity = list(identity)
    fields = ["sub", "scanner", "day", "file", *identity]
    if (not identity or len(set(fields)) != len(fields) or
            not acquisitions.columns.is_unique or not set(fields) <= set(acquisitions)):
        raise ValueError("Missing or duplicate acquisition columns")
    if not isinstance(minimum_scanners, int) or minimum_scanners < 2:
        raise ValueError("At least two scanners required")
    people = pd.Index(list(participants))
    if (len(people) < 2 or people.has_duplicates or people.isna().any()
            or (people.astype(str).str.strip() == "").any()):
        raise ValueError("Invalid participant roster")
    data = acquisitions.reset_index(drop=True).copy()
    for key in ("sub", "scanner", "file"):
        if data[key].isna().any() or data[key].astype(str).str.strip().eq("").any():
            raise ValueError("Missing participant, scanner or scan path")
    if set(data["sub"]) != set(people):
        raise ValueError("Available participants differ from the roster")
    if data["file"].duplicated().any():
        raise ValueError("Repeated scan path")
    names = data["file"].astype(str).str.rsplit("/", n=1).str[-1]
    if pd.DataFrame({"s": data["sub"], "m": data["scanner"], "f": names}).duplicated().any():
        raise ValueError("Ambiguous scan filename")
    data["day"] = pd.to_numeric(data["day"], errors="coerce")
    included, excluded = [], {}
    for scanner, group in data.groupby("scanner", sort=True, observed=True):
        ids = group[identity].astype("string").apply(lambda s: s.str.strip())
        day = group["day"].to_numpy(dtype=float, na_value=np.nan)
        if ids.isna().any().any() or ids.isin(["", "n/a", "NA", "unknown"]).any().any():
            excluded[scanner] = "unknown identity"
        elif (ids.nunique() != 1).any():
            excluded[scanner] = "identity or protocol changed"
        elif not np.isfinite(day).all() or (day % 1 != 0).any() or (day < 0).any():
            excluded[scanner] = "ambiguous day"
        elif group["sub"].nunique() != len(people):
            excluded[scanner] = "incomplete roster"
        else:
            included.append(scanner)
    if len(included) < minimum_scanners:
        raise ValueError(f"Too few complete stable scanners ({len(included)})")
    keep = data[data["scanner"].isin(included)].copy()
    ordered = keep.assign(_basename=keep["file"].astype(str).str.rsplit("/", n=1).str[-1])
    first = ordered.sort_values(["sub", "scanner", "day", "_basename"]).drop_duplicates(
        ["sub", "scanner"]
    )
    return TravellingPanel(keep.loc[first.index].reset_index(drop=True), excluded)


def verify_travelling_selection(folder, sha256, *, ledger="selection.json"):
    """Read an independently pinned selection and verify every staged image.

    The hash must be supplied by the analysis operator from the acquisition
    record. Do not derive the expected hash from the file under examination.
    """
    from hashlib import sha256 as digest
    import json
    from pathlib import Path
    import re

    root = Path(folder)
    if not isinstance(ledger, str) or Path(ledger).name != ledger or not ledger.endswith(".json"):
        raise ValueError("Expected a ledger filename in the panel directory")
    raw = (root / ledger).read_bytes()
    if digest(raw).hexdigest() != sha256:
        raise ValueError("The locked selection changed")
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty selection")
    pairs, tags, hashes = set(), set(), set()
    for row in rows:
        tag = row["tag"]
        pair = (row["sub"], row["scanner"])
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", tag) or not all(pair) or
                row["staged"] not in (f"scans/{tag}_T1w.nii.gz", f"scans/{tag}_T1w.nii")):
            raise ValueError("Invalid scan identifier or path")
        if tag in tags or pair in pairs or row["sha256"] in hashes:
            raise ValueError("Duplicate tag, acquisition or image")
        pairs.add(pair)
        tags.add(tag)
        hashes.add(row["sha256"])
        path = root / row["staged"]
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Unexpected linked scan")
        h = digest()
        with path.open("rb") as image:
            while chunk := image.read(1024 * 1024):
                h.update(chunk)
        if h.hexdigest() != row["sha256"]:
            raise ValueError("Staged image checksum mismatch")
    people, sites = map(set, zip(*pairs))
    if min(len(people), len(sites)) < 2 or len(pairs) != len(people) * len(sites):
        raise ValueError("Incomplete travelling panel")
    return rows


def travelling_volumes(folder, sha256, features, *, ledger="selection.json"):
    """Collect every locked scan, marking failed T1 QC or eTIV explicitly.

    Expects the standard PIE FastSurfer outputs in fs/<tag>. No participant
    is dropped. Callers must check qc_pass on the whole panel before scoring.
    Feature columns use the same vol_ convention as build_idp_table.
    """
    from pathlib import Path

    from pie.imaging import fastsurfer, manifest
    from pie.imaging.features import _clean

    if isinstance(features, str):
        raise ValueError("Pass feature names as a sequence")
    columns = list(features)
    if (not columns or len(columns) != len(set(columns)) or
            not all(c.startswith("vol_") for c in columns)):
        raise ValueError("Expected distinct regional volumes")
    rows = verify_travelling_selection(folder, sha256, ledger=ledger)
    out = []
    for entry in rows:
        base = Path(folder) / "fs" / entry["tag"]
        row = {key: entry[key] for key in ("sub", "scanner", "age", "sex")}
        row.update(dict.fromkeys(columns, np.nan))
        row.update(eTIV=np.nan, qc_pass=0, qc_reason="missing statistics")
        stats = base / fastsurfer.STATS_FILE
        if stats.is_file():
            try:
                parsed = fastsurfer.parse_stats(stats)
                volumes = {"vol_" + _clean(k): v for k, v in parsed.items() if not k.endswith("Vol")}
                row.update({c: volumes.get(c, np.nan) for c in columns})
                needed = {c: volumes[c] for c in manifest.T1_NONEMPTY_VOLUMES}
                needed["BrainSegVol"] = parsed["BrainSegVol"]
                row["eTIV"] = fastsurfer.valid_etiv(base / "mri")
                if (not np.isfinite(list(needed.values())).all() or
                        not manifest.QC["t1"](pd.DataFrame([needed])).iat[0]):
                    row["qc_reason"] = "T1 QC"
                elif not np.isfinite(row["eTIV"]) or row["eTIV"] <= 0:
                    row["qc_reason"] = "invalid eTIV"
                else:
                    row.update(qc_pass=1, qc_reason="passed")
            except (OSError, ValueError, KeyError, IndexError):
                row["qc_reason"] = "unreadable or incomplete statistics"
        out.append(row)
    return pd.DataFrame(out)
