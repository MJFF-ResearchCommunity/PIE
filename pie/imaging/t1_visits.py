"""Produce a private, scan-level review list for adult longitudinal T1 tables.

Use raw eTIV from PIE's build_idp_table, before any fallback head-size
substitution. Never use repeat-based decisions in prospective predictors.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pie.imaging.t1_reliability import etiv_consistency


FIELDS = ("etiv_status", "etiv_review", "etiv_n_valid", "etiv_n_missing", "etiv_spread")


def review_etiv_visits(table, *, subject="PATNO", scan="IMAGEID"):
    """Return a companion table with one row per scan, preserving order and index.

    Requires unique scans within person and comparable estimates in the
    eTIV column. Invalid estimates need review and are excluded from
    comparisons only. All scans retain the person's counts. Spread is a
    fraction, missing if fewer than two valid estimates are available.
    No support for mixing PIE estimates and fallback TIV in a single column.
    The user is responsible for supplying a comparable acquisition series.
    """
    keys = [subject, scan, "eTIV"]
    if (len(set(keys + list(FIELDS))) != len(keys)+len(FIELDS) or
            not table.columns.is_unique or not set(keys).issubset(table)):
        raise ValueError("Need distinct participant, scan and raw eTIV columns")
    out = table[keys].copy()
    for key in (subject, scan):
        col = out[key]
        if (col.isna().any() or col.astype(str).str.strip().eq("").any() or
                col.nunique() != col.astype(str).str.strip().nunique() or
                not col.astype(str).eq(col.astype(str).str.strip()).all()):
            raise ValueError("Need complete, unambiguous scan and participant IDs")
    if out.duplicated([subject,scan]).any():
        raise ValueError("Repeated records for one scan cannot count as repeat scans")
    values = out["eTIV"]
    if pd.api.types.is_bool_dtype(values) or pd.api.types.is_complex_dtype(values):
        raise ValueError("Expected real-valued volumes")
    v = pd.to_numeric(values, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(v) & (v>0)
    status = np.full(len(v), "unavailable", dtype=object)
    review = ~valid
    n_valid = np.zeros(len(v),dtype=int)
    n_missing = np.zeros_like(n_valid)
    spread = np.full(len(v),np.nan)
    for indices in out.groupby(subject, sort=False, observed=True).indices.values():
        good = indices[valid[indices]]
        n_valid[indices] = len(good)
        n_missing[indices] = len(indices) - len(good)
        if len(good):
            check = etiv_consistency(v[good])
            status[good] = check.status
            spread[good] = check.spread
            review[good[list(check.review_indices)]] = True
    for field, data in zip(FIELDS, (status, review, n_valid, n_missing, spread)):
        out[field] = data
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path, help="Private PIE T1 IDP table (CSV)")
    p.add_argument("output", type=Path, help="New private review file (CSV)")
    p.add_argument("--subject", default="PATNO")
    p.add_argument("--scan", default="IMAGEID")
    args = p.parse_args()
    cols = [args.subject, args.scan, "eTIV"]
    d = pd.read_csv(args.table, usecols=cols, dtype={k: str for k in cols[:2]})
    out = review_etiv_visits(d, subject=args.subject, scan=args.scan)
    out.to_csv(args.output, mode="x", index=False)
    print(f"{len(out)} scans, {out.etiv_review.sum()} for review")


if __name__ == "__main__":
    main()
