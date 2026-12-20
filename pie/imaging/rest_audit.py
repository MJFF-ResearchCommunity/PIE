"""Independent, aggregate quality checks for resting acquisitions and XCP-D tables."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from .fmri_connectivity import network_means


def t1_availability(selection, sessions, archive, *, pattern):
    """Count date-matched T1 candidates, without treating a missing file as an exclusion.

    Return aggregate counts and a private request list. Only the index is
    inspected. Presence does not establish readable or usable image data.
    """
    def keys(df, date):
        return pd.MultiIndex.from_arrays([pd.to_numeric(df["patno"], errors="raise"),
                                          pd.to_datetime(df[date], errors="raise").dt.normalize()])

    if selection[["patno", "date", "stratum"]].isna().any().any() or selection.duplicated(["patno", "stratum"]).any():
        raise ValueError("Missing or repeated scan assignment")
    use = (archive.desc.str.contains(pattern, case=False, na=False)
           & ~archive.desc.str.contains("flair", case=False, na=False))
    k = keys(selection, "date")
    held = k.isin(keys(sessions.dropna(subset=["session_date"]), "session_date"))
    alternate = ~held & k.isin(keys(archive[use], "date"))
    needs = ~held & ~alternate
    counts = selection.assign(sessions=held, archive=alternate, missing=needs)
    return (counts.groupby("stratum")[["sessions", "archive", "missing"]].sum().to_dict("index"),
            selection.loc[needs, ["patno", "date", "stratum"]].copy())


def _table(path, *, precision=None):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        names = next(csv.reader(f, delimiter="\t"))
    if len(set(names)) != len(names) or not all(names):
        raise ValueError("Missing or duplicate column names")
    return pd.read_table(path, float_precision=precision)


def check_parcels(timeseries, reference, atlas, *, tolerance=1e-6):
    """Verify a run's Pearson matrix against its time series, matching by name.

    Accept both legacy XCP-D label tables and current name tables.
    Return an aggregate discrepancy and cortical features ordered by atlas
    index. Exclude whole missing parcels only, never pairwise censor frames.
    """
    ts, matrix, meta = _table(timeseries), _table(reference).set_index("Node"), _table(atlas)
    meta = meta[meta["index"] > 0].sort_values("index")
    names = pd.Index(meta["name" if "name" in meta else "label"])
    if (not names.is_unique or names.hasnans or not meta["index"].is_unique
            or not matrix.index.is_unique or not all(set(x) == set(names)
            for x in [matrix.columns, matrix.index, ts.columns])):
        raise ValueError("Inconsistent parcel identifiers")
    x = ts.loc[:, names].to_numpy(float)
    r = matrix.loc[names, names].to_numpy(float)
    if (len(x) < 3 or np.isinf(x).any() or np.isinf(r).any() or (np.abs(r) > 1 + 1e-12).any()
            or not np.allclose(r, r.T, atol=1e-12, rtol=0, equal_nan=True)):
        raise ValueError("Invalid time series or Pearson matrix")
    present = ~np.isnan(x).all(axis=0)
    if (not np.isfinite(x[:, present]).all() or present.sum() < 2
            or (np.ptp(x[:, present], axis=0) == 0).any()):
        raise ValueError("Partial, constant or insufficient parcel signals")
    corr = np.full_like(r, np.nan)
    corr[np.ix_(present, present)] = np.corrcoef(x[:, present].T)
    def edges(m):
        return np.arctanh(np.clip(m[np.triu_indices(len(m), 1)], -1 + 1e-7, 1 - 1e-7))
    z, ref = edges(corr), edges(r)
    finite = np.isfinite(z)
    same = np.array_equal(finite, np.isfinite(ref))
    err = float(np.max(np.abs(z[finite] - ref[finite]))) if same and finite.any() else None
    check = dict(parcels=len(names), frames=len(x), compared=int(finite.sum()) if same else 0,
                 mask_equal=same, maximum=err, passed=err is not None and err <= tolerance)
    cortical = meta["network_label"].notna().to_numpy()
    labels = meta.loc[cortical, "network_label"].tolist()
    networks = network_means(edges(corr[np.ix_(cortical, cortical)]), labels)
    return check, z, networks


def paired_patterns(first, second):
    """Bidirectional unique matching by correlation across common finite edges."""
    a, b = np.asarray(first, float), np.asarray(second, float)
    if a.shape != b.shape or a.ndim != 2 or len(a) < 2:
        raise ValueError("Expected two matched matrices")
    common = np.isfinite(a).all(0) & np.isfinite(b).all(0)
    x = np.concatenate((a, b))[:, common]
    if common.sum() < 2 or (np.ptp(x, axis=1) == 0).any():
        raise ValueError("Insufficient shared variance")
    r = np.corrcoef(x)[:len(a), len(a):]
    hits = []
    for table in (r, r.T):
        maxima = table == table.max(axis=1, keepdims=True)
        hits.append(int(np.sum(maxima.diagonal() & (maxima.sum(axis=1) == 1))))
    return dict(n=len(a), common_edges=int(common.sum()), hits=hits)


def precision_profile(timeseries, reference):
    """Diagnose Pearson storage effects after validating the parcel identities."""
    ts = _table(timeseries, precision="round_trip")
    r = _table(reference, precision="round_trip").set_index("Node").loc[ts.columns, ts.columns].to_numpy(float)
    upper = np.triu_indices(len(r), 1)
    a = np.corrcoef(ts.to_numpy(float).T)[upper]
    b = r[upper]
    if not np.array_equal(np.isfinite(a), np.isfinite(b)):
        raise ValueError("Incompatible edge masks")
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a):
        raise ValueError("No finite edges")

    def fisher(x):
        return np.arctanh(np.clip(x, -1 + 1e-7, 1 - 1e-7))

    stored = a.astype(np.float32).astype(float)
    return dict(total=len(b), representable=int(np.count_nonzero(b == b.astype(np.float32).astype(float))),
                max_r=float(np.max(np.abs(a - b))), max_z=float(np.max(np.abs(fisher(a) - fisher(b)))),
                outside=int(np.sum(np.abs(fisher(a) - fisher(b)) > 1e-6)),
                rounded_outside=int(np.sum(np.abs(fisher(stored) - fisher(b)) > 1e-6)))
