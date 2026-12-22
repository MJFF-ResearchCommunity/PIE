"""Diffusion acquisition schedules, including antipodal and repeated encodings."""
from itertools import permutations, product

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .coordinate_transfer import _unit, fsl_to_ras


def _schedule(pair, b0, affine):
    b, g = (np.asarray(x, float) for x in pair)
    if (b.ndim != 1 or g.shape != (3, len(b)) or not np.isfinite(b).all()
            or not np.isfinite(g).all() or np.any(b < 0) or not np.any(b > b0)):
        raise ValueError("Expected finite b-values and matching 3 by N gradient columns")
    mask = b > b0
    vectors = g[:, mask]
    axes = _unit(vectors) if affine is None else fsl_to_ras(vectors, affine)
    return mask, b[mask], axes


def compare_schedules(first, second, *, affines=None, b0=50., b_tolerance=20., degrees=1.):
    """Compare two ordered (b-values, gradients) pairs.

    Supply both native affines for FSL tables. Otherwise the caller warrants a
    common nominal coordinate system. Baseline placement, direction polarity
    and permutation of a matched set are separate questions. A shared table
    alone cannot prove identical acquisition times.
    """
    if (not np.isfinite([b0, b_tolerance, degrees]).all() or b0 < 0 or b_tolerance < 0
            or not 0 <= degrees < 90):
        raise ValueError("Invalid schedule tolerance")
    if affines is not None and (len(affines) != 2 or any(a is None for a in affines)):
        raise ValueError("Provide both native affines")
    a, b = (None, None) if affines is None else affines
    m, u, x = _schedule(first, b0, a)
    n, v, y = _schedule(second, b0, b)
    result = dict(baselines_same=np.array_equal(m, n), diffusion_counts=[len(u), len(v)],
                  status="unmatched", multiple_candidates=None, reversed_at_index=None,
                  incompatible_at_index=None)
    if len(u) != len(v):
        return result
    cutoff = np.cos(np.deg2rad(degrees))-1.e-12
    dots = np.sum(x*y, axis=0)
    aligned = (np.abs(u-v) <= b_tolerance) & (np.abs(dots) >= cutoff)
    chunks = []
    for start in range(0, len(u), 256):
        rows = slice(start, start+256)
        ok = (np.abs(u[rows, None]-v) <= b_tolerance) & (np.abs(x[:, rows].T @ y) >= cutoff)
        i, j = np.nonzero(ok)
        chunks.append((i+start, j))
    row, col = (np.concatenate(axis) for axis in zip(*chunks, strict=True))
    graph = csr_matrix((np.ones(len(row), bool), (row, col)), shape=(len(u), len(v)))
    result.update(incompatible_at_index=int((~aligned).sum()),
                  reversed_at_index=int((aligned & (dots < 0)).sum()),
                  multiple_candidates=bool(np.any(np.bincount(row) > 1) or np.any(np.bincount(col) > 1)))
    if aligned.all():
        result["status"] = "same"
    elif (maximum_bipartite_matching(graph, perm_type="column") >= 0).all():
        result["status"] = "permuted"
    return result


def compatible_bases(first, second, *, b0=50., b_tolerance=20., degrees=1.):
    """Find single signed coordinate permutations explaining an entire sequence.

    These diagnostics never reorient data. External metadata are required to
    identify a physical frame. Each orthogonal map is equivalent to its negative
    for unsigned axes, so return just the proper representatives.
    """
    if (not np.isfinite([b0, b_tolerance, degrees]).all() or b0 < 0 or b_tolerance < 0
            or not 0 <= degrees < 90):
        raise ValueError("Invalid schedule tolerance")
    m, u, x = _schedule(first, b0, None)
    n, v, y = _schedule(second, b0, None)
    if not np.array_equal(m, n) or np.any(np.abs(u-v) > b_tolerance):
        return []
    fits = []
    for axes in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            change = np.eye(3, dtype=int)[list(axes)] * np.array(signs)[:, None]
            if np.linalg.det(change) < 0:
                continue
            error = float(np.max(np.degrees(np.arccos(np.clip(
                np.abs((x*(change @ y)).sum(axis=0)), 0., 1.)))))
            if error <= degrees+1.e-8 or (degrees == 0 and error < 2.e-6):
                fits.append(dict(matrix=change.tolist(), maximum=error))
    return fits
