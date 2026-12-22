"""Paired whole-nigra and posterior sampling checks, independent of inference."""
from itertools import product

from nibabel.affines import apply_affine
import numpy as np

from .individual_nigra import PATCH, SIDES, compare_manual
from .nigral_agreement import _median
from .nigral_rank_metrics import (
    containment_ceiling, posterior_comparison, posterior_reference_proxy, rank_comparison,
    side_containment,
)
from .nigral_reference import sample_count
from .nigral_sampling import MANUAL, ORIGIN, _affine, _rigid

METHODS = ("prior", "mask_only", "qsm")


def native_metrics(patch, manual, grid):
    """Report both sides using the entire native annotation, even outside the crop."""
    sides = compare_manual(patch, manual, grid)
    unit = abs(np.linalg.det(grid[:3, :3]))
    truth = np.asanyarray(manual.dataobj)
    for name, code in SIDES:
        difference = np.count_nonzero(patch == code)-np.count_nonzero(truth == code)
        sides[name]["error_mm3"] = float(unit*abs(difference))
    return sides


def anatomical_summary(rows, *, planned):
    """Compute participant-level bilateral overlap and separate native spatial tests."""
    if len(rows) != planned or planned < 2:
        raise ValueError("Incomplete paired data")
    result = {}
    for key in ("t1", "qsm", "three"):
        success = np.ones(planned, bool)
        bilateral = np.zeros(planned)
        sides = {}
        for name, _ in SIDES:
            records = [r[key][name] for r in rows]
            d, c, distance, error = (np.array([row[k] for row in records], float)
                                     for k in ("dice", "containment", "mm", "error_mm3"))
            present = np.array([r["present"] for r in records], bool)
            if (not np.array_equal(np.isfinite(distance), present) or np.isinf(distance).any()
                    or not np.isfinite([d, c, error]).all() or np.any((d < 0) | (d > 1))
                    or np.any((c < 0) | (c > 1) | (distance < 0) | (error < 0))
                    or np.any(~present & ((d != 0) | (c != 0)))):
                raise ValueError("Invalid anatomical measurement")
            bilateral += .5*d
            success &= present & (d >= .60) & (distance <= 2.5) & (c >= .75)
            sides[name] = dict(present=int(present.sum()), dice=_median(d, 20261221),
                               containment=_median(c, 20261221), mm=_median(distance, 20261221),
                               error_mm3=_median(error, 20261221),
                               spatial=bool(present.all() and np.median(c) >= .75
                                            and np.median(distance) <= 2.5))
        summary = _median(bilateral, 20261221)
        complete = all(v["present"] == planned for v in sides.values())
        result[key] = dict(dice=summary, sides=sides, passed=int(success.sum()), complete=complete,
                           spatial=all(v["spatial"] for v in sides.values()),
                           overlap=bool(complete and summary["median"] >= .7 and summary["ci"][0] >= .65))
        if key == "t1":
            baseline = bilateral
            before = success
        if key == "qsm":
            change = _median(bilateral-baseline, 20261221)
            result[key].update(change=change, gained=int((success & ~before).sum()),
                               lost=int((before & ~success).sum()),
                               improved=bool(result[key]["overlap"] and result["t1"]["complete"]
                                             and change["ci"][0] > 0))
    return result


def _native_points(patch, source_grid, to_anatomy, reference, reference_grid, codes=(1, 2)):
    """Project predictions onto a reference lattice, retaining all manual positives.

    Only interpolate within the transformed patch bounds to limit memory.
    Crop offsets are applied on the source grid. Reject a clipped prediction.
    """
    patch = np.asarray(patch)
    reference = np.asarray(reference)
    if (patch.shape != PATCH or not np.isin(patch, (0, *MANUAL)).all() or reference.ndim != 3
            or len(codes) != 2 or min(codes) <= 0 or codes[0] == codes[1]):
        raise ValueError("Need paired anatomical labels")
    mapping = np.linalg.inv(_affine(reference_grid)) @ _rigid(to_anatomy) @ _affine(source_grid)
    points = np.argwhere(patch > 0)
    pred = np.empty(0, np.uint8)
    coords = np.empty((0, 3), dtype=int)
    if len(points):
        corners = np.array(list(product(*zip(points.min(0)-.5, points.max(0)+.5))))
        box = apply_affine(mapping, corners+ORIGIN)
        if np.any(box.min(0) < -.5) or np.any(box.max(0) > np.asarray(reference.shape)-.5):
            raise ValueError("Predicted anatomy outside reference")
        lo = np.maximum(0, np.floor(box.min(0)).astype(int))
        hi = np.minimum(reference.shape, np.ceil(box.max(0)).astype(int)+1)
        indices = np.indices(hi-lo).reshape(3, -1).T+lo
        local = np.floor(apply_affine(np.linalg.inv(mapping), indices)+.5).astype(int)-ORIGIN
        valid = ((local >= 0) & (local < PATCH)).all(axis=1)
        pred = patch[tuple(local[valid].T)]
        coords = indices[valid]
    return coords, pred


def transfer_dice(patch, source_grid, to_anatomy, reference, reference_grid, codes=(1, 2)):
    """Compute side-matched Dice on the full manual reference grid."""
    reference = np.asarray(reference)
    coords, pred = _native_points(patch, source_grid, to_anatomy, reference, reference_grid, codes)
    truth = reference[tuple(coords.T)]
    result = []
    for code, target in zip(MANUAL, codes, strict=True):
        n = np.count_nonzero(reference == target)
        if not n:
            raise ValueError("Missing anatomical reference")
        selected = pred == code
        result.append(float(2*np.sum(selected & (truth == target))/(n+selected.sum())))
    return result


def reference_diagnostics(patch, source_grid, to_anatomy, reference, reference_grid, codes=(1, 2)):
    """Measure error components using truth, never export a label-corrected transform.

    The second Dice value removes only the rounded centroid difference for
    each side. It describes residual overlap and is unavailable at inference.
    """
    reference = np.asarray(reference)
    grid = _affine(reference_grid)
    coords, pred = _native_points(patch, source_grid, to_anatomy, reference, grid, codes)
    result = []
    for code, target in zip(MANUAL, codes, strict=True):
        p, q = coords[pred == code], np.argwhere(reference == target)
        if not len(p) or not len(q):
            raise ValueError("Need both masks for centroid diagnostics")
        difference = p.mean(0)-q.mean(0)
        offset = grid[:3, :3] @ difference
        centered = p-np.rint(difference).astype(int)
        valid = np.all((centered >= 0) & (centered < reference.shape), axis=1)
        count = len(p)+len(q)
        result.append(dict(distance_mm=float(np.linalg.norm(offset)), anterior_mm=float(offset[1]),
                           volume_ratio=len(p)/len(q),
                           dice=float(2*np.count_nonzero(reference[tuple(p.T)] == target)/count),
                           centered_dice=float(2*np.count_nonzero(
                               reference[tuple(centered[valid].T)] == target)/count)))
    return result


def score_sampling(data, truth, reference_grid, codes, prior):
    """Compare unshifted QSM ranking, a mask-only change and joint placement."""
    proxy = posterior_reference_proxy(truth, reference_grid, codes)
    result = {}
    for mm in ("20", "25"):
        row = {k: [] for k in (*METHODS, "ceiling")}
        row["proxy"] = {k: [] for k in METHODS}
        for j in range(2):
            prefix = f"{mm}_{j}_"
            grid = data[prefix+"grid"]
            n = sample_count(grid, 96.)
            for key in (*METHODS, "ceiling"):
                pool = key == "ceiling"
                mask = data[prefix+("full" if pool else key)]
                whole, back = [], []
                for side, code in enumerate(codes, 101):
                    args = (reference_grid, data["transform"])
                    if pool:
                        value = containment_ceiling(mask, grid, truth, *args, side=side, code=code)
                    elif np.sum(mask == side) < n:
                        value = None
                        back.append(None)
                    else:
                        value = side_containment(mask, grid, truth, *args, side=side, code=code)
                        back.append(side_containment(mask, grid, proxy, *args, side=side, code=side-100))
                    whole.append(value)
                row[key].append(whole)
                if not pool:
                    row["proxy"][key].append(back)
        if row["prior"] != prior[mm]["original"] or row["proxy"]["prior"] != prior[mm]["before_proxy"]:
            raise ValueError("Different baseline measurements")
        for key in ("qsm", "mask_only"):
            for a, b in zip(np.ravel(row[key]), np.ravel(row["ceiling"]), strict=True):
                if (a is None) != (b is None) or (a is not None and a > b+1.e-10):
                    raise ValueError("Inconsistent candidate bound")
        row["prior_ceiling"] = prior[mm]["ceiling"]
        result[mm] = row
    return result


def placement_summary(rows):
    """Apply the historical 100-person threshold without dropping failed samples."""
    if len(rows) != 100:
        raise ValueError("Require all 100 scheduled cases")
    result = {}
    for mm in ("20", "25"):
        panel = [row[mm] for row in rows]
        summary = rank_comparison(panel, planned=100, baseline="prior", comparators=METHODS[1:])
        proxy = posterior_comparison([r["proxy"] for r in panel], planned=100, baseline="prior",
                                     comparators=METHODS[1:])
        passes = {k: np.array([r[k] for r in panel], float).min((1, 2)) >= .75
                  for k in ("prior_ceiling", "ceiling", "qsm")}
        old, new = passes["prior_ceiling"], passes["ceiling"]
        evidence = proxy["qsm"]["change_pp"]
        summary.update(proxy=proxy, adequate=summary["qsm"]["adequate"] >= 90,
                       favorable_proxy=bool(summary["qsm"]["improved"] and evidence["complete"] == 100
                                            and evidence["ci"][0] >= 0),
                       possible=int(new.sum()), previously_impossible=int((~old).sum()),
                       newly_possible=int((~old & new).sum()), newly_impossible=int((old & ~new).sum()),
                       recovered=int((~old & passes["qsm"]).sum()))
        result[mm] = summary
    return result


def sampling_grids(source_grid, shape, *, spacing=2., angle=10.):
    """Cross rotation, joint in-plane offset and through-plane offset.

    Yield binary keys in that order. Offsets of half a voxel follow the
    rotated grid. The physical center before offsets stays fixed.
    """
    size = np.asarray(shape)
    if (size.shape != (3,) or size.dtype.kind not in "iu" or (size < 1).any()
            or not np.isfinite([spacing, angle]).all() or spacing <= 0 or not 0 < angle < 90):
        raise ValueError("Invalid grid geometry")
    center = apply_affine(_affine(source_grid), ORIGIN+(np.array(PATCH)-1)/2)
    for turn, xy, z in product(range(2), repeat=3):
        theta = np.deg2rad(turn*angle)
        c, s = np.cos(theta), np.sin(theta)
        grid = np.eye(4)
        grid[:3, :3] = spacing*np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        grid[:3, 3] = center-grid[:3, :3] @ ((size-1)/2-.5*np.array([xy, xy, z]))
        yield f"{turn}{xy}{z}", grid


def geometry_summary(rows, *, planned):
    """Compare factor levels within each participant before resampling people."""
    keys = ["".join(bits) for bits in product("01", repeat=3)]
    if len(rows) != planned or planned < 2 or any(set(r) != set(keys) for r in rows):
        raise ValueError("Missing grid combinations")
    x = np.array([[r[k] for k in keys] for r in rows], float)
    if x.shape != (planned, 8, 2) or np.any((x < 0) | (x > 1)):
        raise ValueError("Need eight ordered bilateral observations")
    worst = x.min(2)*100
    passed = worst >= 75.
    cells = {k: dict(passed=int(passed[:, j].sum()), worst=_median(worst[:, j], 20261221))
             for j, k in enumerate(keys)}
    contrasts = {}
    for axis, name in enumerate(("rotation", "in_plane", "slice")):
        enabled = np.array([k[axis] == "1" for k in keys])
        delta = worst[:, enabled].mean(1)-worst[:, ~enabled].mean(1)
        rate = 100*(passed[:, enabled].mean(1)-passed[:, ~enabled].mean(1))
        contrasts[name] = dict(containment_pp=_median(delta, 20261221),
                               pass_rate_pp=_median(rate, 20261221),
                               group_rate_difference_pp=float(rate.mean()))
    return dict(planned=planned, all_eight=int(passed.all(1).sum()), cells=cells, contrasts=contrasts)


def sampled_overlap(selection, grid, truth, reference_grid, *, side, code, subdivisions):
    """Check sampling density sensitivity in a shared physical reference frame.

    Outside points count as misses. The nearest label index rounds upward at ties.
    Memory use for the subvoxel lattice is bounded independently of mask volume.
    """
    from .nigral_sampling import _subsamples

    mask, labels = np.asarray(selection), np.asarray(truth)
    if (mask.ndim != 3 or labels.ndim != 3 or side not in (101, 102)
            or not isinstance(code, (int, np.integer)) or isinstance(code, bool) or code < 1
            or not isinstance(subdivisions, (int, np.integer)) or isinstance(subdivisions, bool)
            or not 1 <= subdivisions <= 16):
        raise ValueError("Require 3D arrays, side, positive label and 1 to 16 subdivisions")
    mapping = np.linalg.inv(_affine(reference_grid)) @ _affine(grid)
    points = np.argwhere(mask == side)
    if not len(points):
        return None
    hits = 0
    n = int(subdivisions)
    for start in range(0, len(points), 32):
        idx = _subsamples(points[start:start+32], mapping, n).reshape(-1, 3)
        inside = np.all((idx >= 0) & (idx < labels.shape), axis=1)
        values = labels[tuple(idx[inside].T)]
        if not np.isfinite(values).all():
            raise ValueError("Invalid reference sample")
        hits += np.count_nonzero(values == code)
    return float(hits / (len(points)*n**3))
