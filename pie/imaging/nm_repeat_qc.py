"""Research QC for neuromelanin slab registration and blind paired matching."""
from itertools import product

import numpy as np

from .dwi import _register_volume, _sitk_native
from .nm import compatible_repeats


def _points(image):
    size = np.asarray(image.GetSize(), float) - 1
    return np.asarray([image.TransformContinuousIndexToPhysicalPoint(tuple(size * f))
                       for f in product((.25, .5, .75), repeat=3)])


def _map(tx, xyz):
    return np.array([tx.TransformPoint(tuple(p)) for p in xyz])


def _rms(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def round_trip(fixed, moving, forward, reverse):
    """Evaluate both directions in physical space, with a separate overlap guard."""
    errors, coverage = [], []
    for a, b, u, v in ((fixed, moving, forward, reverse), (moving, fixed, reverse, forward)):
        xyz = _points(a)
        mapped = _map(u, xyz)
        errors.append(_rms(_map(v, mapped), xyz))
        ijk = np.array([b.TransformPhysicalPointToContinuousIndex(tuple(p)) for p in mapped])
        coverage.append(int(((ijk >= 0) & (ijk <= np.array(b.GetSize()) - 1)).all(1).sum()))
    if not np.isfinite(errors).all():
        raise ValueError("Invalid transform")
    return max(errors), min(coverage)


def check_repeat_alignment(paths):
    """Audit the same transform estimator as average_repeats, independently of outcomes."""
    rows, info = compatible_repeats(paths, minimum=2)
    if len(rows) != 2:
        raise ValueError("Expected exactly two magnitude volumes")
    slabs = []
    for row in rows:
        image = row["image"]
        data = np.asarray(image.dataobj, np.float32)
        if (not np.isfinite(data).all() or not np.ptp(data) or not np.isfinite(image.affine).all()
                or np.linalg.matrix_rank(image.affine[:3, :3]) < 3):
            raise ValueError("Invalid slab")
        slabs.append(_sitk_native(data, image.affine))
    a, b = slabs

    def fit(x, y):
        return _register_volume(x, y, sampling=.2, iterations=60)

    control = _translation_control(a)
    error, coverage = round_trip(a, b, fit(a, b), fit(b, a))
    return dict(control_mm=control, roundtrip_mm=error, in_bounds=coverage,
                missing_identity=info["n_missing_acquisition_identity"])


def match_dopamine_scan(candidates, *, development, gre_mt, native, siemens, full_slab,
                        slab_mm, nm_qc, laterality, independent):
    """Blind scan selection for one otherwise eligible, first PD study visit.

    Candidates must use signed integer day offsets from the NM scan. No
    measured contrast or binding value is needed to select a scan.
    """
    flags = (gre_mt, native, siemens, full_slab, nm_qc, laterality, independent)
    if (development is not False or any(flag is not True for flag in flags)
            or not isinstance(slab_mm, (int, float)) or not np.isfinite(slab_mm) or slab_mm < 24):
        return None
    eligible = []
    seen = set()
    for scan in candidates:
        day = scan.get("offset_days")
        key = scan.get("scan")
        if (scan.get("tracer") != "ioflupane" or scan.get("modality") != "SPECT"
                or scan.get("region") != "postcommissural_putamen"
                or scan.get("reference") != "cerebral_white_matter"
                or any(scan.get(k) is not True for k in ("laterality", "bilateral", "qc"))
                or type(day) is not int or abs(day) > 180):
            continue
        if not isinstance(key, str) or not key.strip() or key.strip() in seen:
            return None
        seen.add(key.strip())
        eligible.append((abs(day), day, key))
    eligible.sort()
    if not eligible or (len(eligible) > 1 and eligible[0][:2] == eligible[1][:2]):
        return None
    return eligible[0][2]


def _translation_control(a):
    import SimpleITK as sitk
    # Simulate translation toward +axis 0. Resample takes output -> input.
    shift = 2. * np.asarray(a.GetDirection()).reshape(3, 3)[:, 0]
    moved = sitk.Resample(a, a, sitk.TranslationTransform(3, tuple(-shift)), sitk.sitkLinear, 0.)
    points = _points(a)
    tx = _register_volume(a, moved, sampling=.2, iterations=60)
    return _rms(points + shift, _map(tx, points))


def translation_control(image):
    """Image-only positive control, independent of any second acquisition."""
    data = np.asarray(image.dataobj, np.float32)
    if (data.ndim != 3 or not np.isfinite(data).all() or not np.ptp(data)
            or not np.isfinite(image.affine).all() or np.linalg.matrix_rank(image.affine[:3, :3]) < 3):
        raise ValueError("Invalid control slab")
    return _translation_control(_sitk_native(data, image.affine))
