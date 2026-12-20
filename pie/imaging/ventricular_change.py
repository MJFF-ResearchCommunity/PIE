"""Experimental within-person ventricular signal change, with symmetric region estimation.

Never use a multi-visit reference for baseline prediction. These intensity
integrals are not calibrated clinical or manual segmentation volumes.
"""
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import distance_transform_edt


def symmetric_reference(images):
    """Equal-weight average on a previously aligned grid, invariant to visit order."""
    stack = np.asarray(images, dtype=np.float32)
    if stack.ndim != 4 or len(stack) < 2 or not np.isfinite(stack).all():
        raise ValueError("Need multiple finite aligned 3D images")
    return np.sort(stack, axis=0).mean(axis=0, dtype=np.float64).astype(np.float32)


def ventricular_signal(image, core, spacing):
    """Return CSF-like mL inside an atlas-guided expansion band, with local scaling."""
    y, region, step = np.asarray(image), np.asarray(core), np.asarray(spacing, float)
    if (region.ndim != 3 or region.dtype != bool or y.shape != region.shape
            or step.shape != (3,) or not np.isfinite(step).all() or (step <= 0).any()
            or not np.isfinite(y).all() or not region.any()):
        raise ValueError("Invalid region or geometry")
    idx = np.argwhere(region)
    padding = np.ceil(6 / step).astype(int)
    start, end = idx.min(0) - padding, idx.max(0) + padding + 1
    if np.any(start < 0) or np.any(end > y.shape):
        raise ValueError("Incomplete reference ring")
    box = tuple(map(slice, start, end))
    region, y = region[box], y[box]
    distance = distance_transform_edt(~region, sampling=step)
    ring = (distance > 2) & (distance <= 6)
    if not ring.any():
        raise ValueError("Empty reference ring")
    low = np.percentile(y[region], 10)
    high = np.percentile(y[ring], 75)
    if high <= low or high <= 0:
        raise ValueError("Invalid ventricular contrast")
    fraction = np.clip(1.5 - 2 * (y[distance <= 2] - low) / (high - low), 0, 1)
    volume = float(fraction.sum(dtype=float) * step.prod() / 1000)
    if volume <= 0:
        raise ValueError("Empty volume")
    return volume


def compare_regions(scans, *, template, atlas):
    """Compare visit-specific and shared support using a matched FSL template and HO atlas.

    Use one ITK thread and a deterministic ANTs seed in an isolated worker.
    Interpolate the native T1 just once for each measurement.
    """
    import ants
    from .dwi import _to_ants

    if (len(scans) < 2 or template.shape != atlas.shape or
            not np.allclose(template.affine, atlas.affine) or
            not np.allclose(template.header.get_zooms(), [2, 2, 2])):
        raise ValueError("Expected matched 2 mm space and several T1 images")
    standard = _to_ants(template)
    label = standard.new_image_like(np.isin(np.asarray(atlas.dataobj), [3, 14]).astype(np.float32))
    # Central 128 x 152 x 128 mm grid. High resolution only where the signal is integrated.
    box = ants.crop_indices(standard, (13, 16, 13), (77, 92, 77))
    grid = ants.resample_image(box, (1, 1, 1), use_voxels=False, interp_type=0)
    aligned, native = [], []
    with TemporaryDirectory() as tmp:
        def resample(source, tx, interpolation):
            return ants.apply_transforms(grid, source, tx["fwdtransforms"], interpolator=interpolation).numpy()

        def roi(target, tag):
            tx = ants.registration(target, standard, type_of_transform="SyN",
                                   outprefix=tmp + "/" + tag, reg_iterations=(40, 20, 0))
            return resample(label, tx, "nearestNeighbor") > .5

        for i, scan in enumerate(scans):
            if len(scan.shape) != 3:
                raise ValueError("One structural volume per visit required")
            img = _to_ants(scan)
            y = img.numpy()
            if not (y > 0).any():
                raise ValueError("Empty T1")
            img = img / float(np.percentile(y[y > 0], 95))
            reduced = ants.resample_image(img, (2, 2, 2), use_voxels=False, interp_type=0)
            rigid = ants.registration(standard, reduced, type_of_transform="Rigid",
                                      outprefix=tmp + "/rigid" + str(i))
            native.append(resample(img, rigid, "linear"))
            aligned.append(rigid["warpedmovout"].numpy())
        mean = symmetric_reference(aligned)
        if not np.array_equal(mean, symmetric_reference(aligned[::-1])):
            raise ValueError("Asymmetric reference")
        shared = roi(standard.new_image_like(mean), "common")
        result = {"independent": [], "shared": []}
        for i, y in enumerate(native):
            own = roi(standard.new_image_like(aligned[i]), "visit" + str(i))
            for key, mask in (("independent", own), ("shared", shared)):
                result[key].append(ventricular_signal(y, mask, grid.spacing))
        return result


def variability_contrast(independent, shared, *, seed=20261219):
    """One complete row per person, one column per visit. Units are percentage points."""
    a, b = [np.asarray(x, float) for x in (independent, shared)]
    if (a.ndim != 2 or min(a.shape) < 2 or a.shape != b.shape
            or not all(np.isfinite(x).all() and (x > 0).all() for x in (a, b))):
        raise ValueError("Expected complete positive volumes")
    x, y = [100 * z.std(axis=1, ddof=1) / z.mean(axis=1) for z in (a, b)]
    ix = np.random.default_rng(seed).integers(0, len(x), size=(10000, len(x)))
    ci = np.percentile(np.median((y - x)[ix], axis=1), [2.5, 97.5])
    return dict(people=len(x), visits=a.shape[1], independent=float(np.median(x)),
                shared=float(np.median(y)), difference=float(np.median(y - x)),
                ci95=ci.tolist(), reduced=bool(ci[1] < 0))
