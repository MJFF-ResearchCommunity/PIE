"""Read and score independently labeled whole nigrae on matched anatomical MRI."""
import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from .nigral_reference import _ordered, reference_containment, sample_count
from .nigral_sampling import MANUAL, ORIGIN, _affine, _membership, _rigid, _subsamples


def downsample_anatomy(image):
    """Decimate an anatomical reference by two, preserving native RAS origin."""
    x = np.array(image.dataobj, np.float32, copy=True)
    if x.ndim != 3 or min(x.shape) < 4 or not np.isfinite(x).all() or np.ptp(x) <= 0:
        raise ValueError("Expected finite anatomical contrast")
    gaussian_filter(x, .5, output=x)
    grid = _affine(image.affine) @ np.diag([2., 2., 2., 1.])
    output = nib.Nifti1Image(x[::2, ::2, ::2].copy(), grid)
    output.header.set_xyzt_units("mm")
    return output


def manual_sides(image, *, left, right, reference_shape, reference_affine):
    """Import integer codes without interpolating or changing manual boundaries.

    Require the paired anatomy's grid. Map the requested codes to 1 (left)
    and 2 (right), verify physical ordering, and ignore other structures.
    """
    affine = _affine(image.affine)
    if (len(image.shape) != 3 or image.shape != tuple(reference_shape)
            or not np.allclose(affine, _affine(reference_affine), rtol=0, atol=1.e-4)):
        raise ValueError("Anatomical and label grids differ")
    if left == right or any(type(code) is not int or code <= 0 for code in (left, right)):
        raise ValueError("Expected separate positive integer hemisphere codes")
    labels = np.zeros(image.shape, dtype=np.uint8, order="F")
    for start in range(0, image.shape[2], 16):
        section = np.s_[:, :, start:start+16]
        values = np.asanyarray(image.dataobj[section])
        if not np.isfinite(values).all() or (values < 0).any() or not np.array_equal(values, np.rint(values)):
            raise ValueError("Expected integer-valued manual annotations")
        for new, old in enumerate((left, right), 1):
            labels[section][values == old] = new
    return _measure(labels, affine)


def paired_manual_sides(left, right, *, reference_shape, reference_affine):
    """Combine two independently stored binary masks on an anatomical grid.

    Accept binary masks coded with any single positive foreground value.
    Never silently drop an overlapping voxel or repair shifted headers.
    """
    shape = tuple(reference_shape)
    grid = _affine(reference_affine)
    if len(shape) != 3 or any(dim < 1 for dim in shape):
        raise ValueError("Expected a nonempty three-dimensional reference")
    labels = np.zeros(shape, np.uint8, order="F")
    for k, image in enumerate((left, right), 1):
        if (image.shape != shape or not np.allclose(
                _affine(image.affine), grid, rtol=0, atol=1.e-4)
                or image.header.get_xyzt_units()[0] not in ("mm", "unknown")):
            raise ValueError("Anatomical and paired label grids differ")
        values = np.asanyarray(image.dataobj)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid manual foreground")
        mask = values > 0
        foreground = values[mask]
        if not foreground.size or not np.all(foreground == foreground[0]):
            raise ValueError("Require one positive binary foreground per side")
        if labels[mask].any():
            raise ValueError("Left and right labels overlap")
        labels[mask] = k
        del mask, values
    return _measure(labels, grid)


def _measure(labels, affine):
    coords = _ordered(labels, affine, (1, 2))
    unit = float(abs(np.linalg.det(affine[:3, :3])))
    return labels, dict(volumes=[len(side)*unit for side in coords],
                        centers=nib.affines.apply_affine(affine, [p.mean(0) for p in coords]).tolist())


def whole_centers(patch, source_affine, to_anatomy):
    """Compute the two model centers in the anatomical image's physical frame."""
    grid = _rigid(to_anatomy) @ _affine(source_affine)
    coords = _ordered(np.asarray(patch), _affine(source_affine), MANUAL)
    return nib.affines.apply_affine(grid, np.asarray([p.mean(0)+ORIGIN for p in coords]))


def score_positions(selections, truth, truth_affine, to_anatomy, *, volume=96., minimum=.75):
    """Score a frozen series of physical grids. Missing sides fail the entire rule."""
    if not selections or not 0 <= minimum <= 1:
        raise ValueError("Require a scheduled set of positions and a containment cutoff")
    evidence, passed = [], True
    for array, grid in selections:
        labels = np.asarray(array)
        if labels.ndim != 3 or not np.isin(labels, (0, 101, 102)).all():
            raise ValueError("Unexpected selection labels")
        required = sample_count(grid, volume)
        counts = [int(np.sum(labels == k)) for k in (101, 102)]
        unit = float(abs(np.linalg.det(grid[:3, :3])))
        proportions = [None, None]
        if min(counts):
            a = reference_containment(labels, grid, truth, truth_affine, to_anatomy)
            proportions = [s["containment"] for s in a]
        elif max(counts):
            # A missing side fails bilateral assessment. Keep the other
            # side's diagnostic without inventing an opposite selection.
            source = _affine(truth_affine)
            reference = np.asarray(truth)
            _ordered(reference, source, (1, 2))
            transform = np.linalg.inv(source) @ _rigid(to_anatomy) @ _affine(grid)
            side = counts.index(max(counts))
            indices = _subsamples(np.argwhere(labels == 101+side), transform, 5)
            proportions[side] = float(_membership(reference == 1+side, indices).mean())
        good = min(counts) >= required and min(proportions) >= minimum
        passed &= good
        evidence.append(dict(counts=counts, mm3=[n*unit for n in counts], containment=proportions,
                             passed=bool(good)))
    worst = [v for row in evidence for v in row["containment"]]
    return dict(passed=bool(passed), positions=evidence, worst=None if None in worst else min(worst))


def summarize_containment(cases, *, planned):
    """Count complete anatomical tests without treating grid positions as people.

    Missing participants must have a failure record. Failures without a
    prediction do not have a defined containment or center distance.
    """
    from collections import Counter

    if type(planned) is not int or planned < 1 or len(cases) != planned:
        raise ValueError("Require the full planned denominator")
    centers = [value for c in cases if not c["issue"] for value in c["center_mm"]]
    if not np.isfinite(centers).all() or any(value < 0 for value in centers):
        raise ValueError("Unexpected center distances")
    summary = dict(planned=planned, issues=dict(Counter(c["issue"] for c in cases if c["issue"])),
                   center_median_mm=float(np.median(centers)) if centers else None,
                   center_max_mm=max(centers, default=None), grid={})
    for spacing in ("2.0", "2.5"):
        summary["grid"][spacing] = {}
        for method in ("full", "fixed", "core"):
            methods = [c["grid"][spacing][method] for c in cases if not c["issue"]]
            if any(len(m["positions"]) != 2 for m in methods):
                raise ValueError("Require both virtual positions for every registered case")
            passed = sum(bool(m["passed"]) for m in methods)
            worst = [m["worst"] for m in methods if m["worst"] is not None]
            minima = [min(v for p in m["positions"] for v in p["mm3"]) for m in methods]
            summary["grid"][spacing][method] = dict(
                passed=passed == planned, passing=passed, evaluated=len(methods),
                complete_sides=len(worst), worst=min(worst, default=None),
                best_minimum=max(worst, default=None), minimum_mm3=min(minima, default=None),
                volume_failures=sum(v < 96.-1.e-6 for v in minima),
                containment_failures=sum(v < .75 for v in worst))
    return summary


def manual_header_views(anatomy, contrast, left, right):
    """Assess small header disagreements on co-acquired anatomy and paired masks.

    Only for documented, intrinsically aligned contrasts. Leave all images and
    manual indices intact. The three interpretations are sensitivity checks.
    They do not repair or bypass a failed strict physical-grid comparison.
    """
    from itertools import product

    shape = anatomy.shape
    if len(shape) != 3 or min(shape) < 2:
        raise ValueError("Expected a three-dimensional reference")
    corners = np.asarray(list(product(*[(0, n-1) for n in shape])), dtype=float)
    base = _affine(anatomy.affine)
    origin = nib.affines.apply_affine(base, corners)

    def read_grids(image):
        if image.shape != shape or image.header.get_xyzt_units()[0] != "mm":
            raise ValueError("Require equal dimensions and physical mm units")
        grids = {}
        for key, getter in (("qform", image.get_qform), ("sform", image.get_sform)):
            affine, code = getter(coded=True)
            if code != 1:
                raise ValueError("Require both scanner coordinates")
            grid = _affine(affine)
            if (nib.aff2axcodes(grid) != nib.aff2axcodes(base)
                    or np.linalg.det(grid[:3, :3])*np.linalg.det(base[:3, :3]) <= 0):
                raise ValueError("Changed anatomical orientation")
            displacement = np.linalg.norm(nib.affines.apply_affine(grid, corners)-origin, axis=1)
            if displacement.max() > 1.:
                raise ValueError("Header displacement exceeds 1 mm")
            grids[key] = grid
        return grids

    a, b, l, r = [read_grids(im) for im in (anatomy, contrast, left, right)]
    for first, second in ((a["sform"], base), (a["sform"], b["sform"]),
                          (l["sform"], r["sform"]), (l["qform"], r["qform"])):
        if not np.allclose(first, second, atol=1.e-4, rtol=0):
            raise ValueError("Within-pair header disagreement")
    truth, _ = paired_manual_sides(left, right, reference_shape=shape, reference_affine=l["sform"])
    views = {}
    for name, grid in {**l, "index": base}.items():
        _, stats = _measure(truth, grid)
        distances = np.linalg.norm(nib.affines.apply_affine(grid, corners)-origin, axis=1)
        views[name] = dict(affine=grid, stats=stats, max_corner_mm=float(distances.max()))
    return truth, views
