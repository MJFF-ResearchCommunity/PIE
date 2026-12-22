"""Pose design and paired evidence for weak angular components."""
import numpy as np
from scipy.spatial.transform import Rotation

from .mixed_frames import _design, amplitudes, frame_design, separate_frames
from .regional_signal import UnresolvedRegion
from .separation_phantom import POSES


def ring(count, tilt):
    """Rotate around evenly spaced axes in the superior-right plane."""
    if type(count) is not int or not 3 <= count <= 6 or not 0. < tilt <= 25.:
        raise ValueError("Expected 3–6 poses and a tilt up to 25 degrees")
    phi = np.arange(count)*2.*np.pi/count
    axes = np.column_stack((np.sin(phi), np.zeros(count), np.cos(phi)))
    return Rotation.from_rotvec(np.deg2rad(tilt)*axes).as_matrix()


def design_report(poses):
    n = len(poses)
    if not n or 300 % n:
        raise ValueError("Unequal direction budget")
    count = 300//n

    def factor(p):
        if not len(p) or not frame_design(p)["identified"]:
            return None
        return float(1./(np.sqrt(count)*np.linalg.svd(_design(p), compute_uv=False)[-1]))

    full = factor(poses)
    deleted = [factor(np.delete(poses, i, axis=0)) for i in range(n)]
    worst = None if None in deleted else max(deleted)
    return dict(**frame_design(poses), count=n, directions=count, factor=full, worst=worst,
                eligible=count >= 48 and full is not None and worst is not None)


def choose_schedule():
    rows = [dict(**design_report(ring(n, t)), tilt=t) for n in range(3, 7) for t in (10, 15, 20, 25)]
    usable = [r for r in rows if r["eligible"]]
    if not usable:
        raise UnresolvedRegion("unusable_schedules")
    choice = min(usable, key=lambda v: (round(v["factor"], 10), v["count"], v["tilt"]))
    return dict(original=design_report(POSES), candidates=rows, selected=choice,
                controls=[design_report(POSES[:i]) for i in (1, 2)])


def agreement_scores(first, second):
    """Square root of positive split agreement over homologous hemispheres."""
    amplitudes(first)
    amplitudes(second)
    a = np.stack([first.anatomy, first.scanner], axis=-3)
    b = np.stack([second.anatomy, second.scanner], axis=-3)
    if a.shape != b.shape:
        raise ValueError("Mismatched split responses")
    return np.sqrt(np.maximum(0., np.sum(a*b, axis=(-2, -1)).mean(axis=-2)))


def weak_scores(coef, poses):
    """Coefficients have axes full/odd/even, scene, side, pose, row and column."""
    x = np.asarray(coef, float)
    if x.ndim != 6 or x.shape[0] != 3 or x.shape[2] != 2:
        raise ValueError("Expected bilateral split angular coefficients")
    full, odd, even = [separate_frames(c, poses) for c in x]
    return full, amplitudes(full), agreement_scores(odd, even)


def null_limits(silent, pure_anatomy, pure_scanner):
    """Simultaneous over two null scenarios for each fixed component."""
    a = np.asarray([silent, pure_anatomy, pure_scanner], float)
    if a.shape != (3, 40, 2) or not np.isfinite(a).all() or np.min(a) < 0:
        raise ValueError("All 40 calibration cases required")
    stronger = np.maximum(a[0], np.column_stack([a[2, :, 0], a[1, :, 1]]))
    return np.sort(stronger, axis=0)[38]
