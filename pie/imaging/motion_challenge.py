"""Research-only native-plane sharpness and controlled motion challenges.

The score consumes only the image and pixel sizes. The independent simulator
constructs synthetic Cartesian line mixtures from reconstructed magnitude data.
Neither the score nor a response to injected motion identifies clinical motion.
"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy import ndimage

from .clinical_t1 import paired_transfer_summary
from .motion_calibration import _concentration


def _plane(magnitude, spacing_mm):
    x = np.asarray(magnitude)
    spacing = np.asarray(spacing_mm, dtype=float)
    if (x.ndim != 2 or min(x.shape) < 32 or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all() or x.min() < 0):
        raise ValueError("Expected one finite nonnegative magnitude plane")
    if (spacing.shape != (2,) or not np.isfinite(spacing).all()
            or np.any((spacing < .1) | (spacing > 3))):
        raise ValueError("Expected two physical pixel sizes in mm")
    return x, spacing


def translate_lines(magnitude, spacing_mm, shifts_mm, *, phase_axis):
    """Mix in-plane translations using the Fourier shift theorem.

    Supply one (axis 0, axis 1) translation in mm for each phase-encoding
    line in *centred frequency order*. Map acquisition time to this order
    before calling. Positive displacement moves content to larger indices.
    For DICOM pixel_array, ROW phase encoding is axis 1, COL is axis 0.

    This uses a periodic field, zero initial phase and magnitude readout.
    It omits rotations, coil sensitivity changes, spin history, through-plane
    motion and scanner reconstruction. A shared trajectory across planes
    models the special case of equal displacement for every partition at
    each phase step. It does not recover observed scanner motion.
    """
    x, spacing = _plane(magnitude, spacing_mm)
    if (isinstance(phase_axis, (bool, np.bool_))
            or not isinstance(phase_axis, (int, np.integer)) or phase_axis not in (0, 1)):
        raise ValueError("Specify phase axis 0 or 1")
    steps = np.asarray(shifts_mm, dtype=float)
    if steps.shape != (x.shape[phase_axis], 2) or not np.isfinite(steps).all():
        raise ValueError("Expected one finite translation vector per phase line")
    if (np.abs(steps) >= np.asarray(x.shape) * spacing / 2).any():
        raise ValueError("Translation exceeds the unambiguous field")
    if not steps.any():
        return x.astype(float, copy=True)
    # Restore FFT order for odd and even matrices. Only the phase axis
    # indexes the trajectory. Both frequencies contribute to the phase.
    shifts = np.fft.ifftshift(steps, axes=0) / spacing
    shape = (-1, 1) if phase_axis == 0 else (1, -1)
    phase = (np.fft.fftfreq(x.shape[0])[:, None] * shifts[:, 0].reshape(shape)
             + np.fft.fftfreq(x.shape[1])[None, :] * shifts[:, 1].reshape(shape))
    mixed = np.fft.fft2(x.astype(float)) * np.exp(-2j * np.pi * phase)
    return np.abs(np.fft.ifft2(mixed))


@dataclass(frozen=True)
class EdgeSpread:
    """Higher scores mean more distributed gradients. Threshold by protocol."""

    local: float
    global_native: float


def edge_spread(magnitude, spacing_mm):
    """Compare local gradient distributions at two physical scales.

    Within the central field, use a fixed 4 by 4 partition of the central
    64% of each dimension. Equal weight per supported patch limits domination
    by bright boundaries, lesions and background. Compare to the unfiltered
    gradient statistic on the full central foreground. Scores are negative
    KL divergences from uniform gradient mass, so zero means maximal spread.
    """
    x, spacing = _plane(magnitude, spacing_mm)
    h, w = x.shape
    u, v = np.ogrid[-1:1:complex(h), -1:1:complex(w)]
    center = (u*u + v*v) <= .82**2
    low, high = np.percentile(x[center], [.5, 99.5])
    if not high > low:
        raise ValueError("No usable contrast")
    y = np.clip((x.astype(float) - low) / (high - low), 0., 1.)
    core = ndimage.binary_erosion(center & (y > .12), iterations=2)
    g = np.hypot(*np.gradient(y, *spacing))[core]
    if len(g) < 128 or g.mean() < 1.e-9:
        raise ValueError("Insufficient head signal or edges")
    # Symmetric boundaries also for odd sizes, skipping the middle row
    # or column in that case to keep reflected patches the same size.
    def sections(n):
        a, b, c = (round(n * fraction) for fraction in (.18, .34, .50))
        c = min(c, n // 2)
        return (slice(a, b), slice(b, c), slice(n-c, n-b), slice(n-b, n-a))

    patches = [(i, j) for i in sections(h) for j in sections(w)]
    scores = []
    for sigma in (.5, 1.5):
        smooth = ndimage.gaussian_filter(y, sigma / spacing)
        gradient = np.hypot(*np.gradient(smooth, *spacing))
        values = []
        for patch in patches:
            mask = core[patch]
            region = gradient[patch][mask]
            if len(region) >= max(32, mask.size / 4) and region.mean() > 1.e-9:
                values.append(-_concentration(region))
        if len(values) < 4:
            raise ValueError("Insufficient supported patches")
        scores.append(np.median(values))
    return EdgeSpread(float(np.mean(scores)), -_concentration(g))


def acquisition_spread(planes, spacing_mm):
    """Aggregate one fixed selection of unique planes from one acquisition."""
    seen = set()
    values = []
    shape = None
    for plane in planes:
        x, _ = _plane(plane, spacing_mm)
        digest = sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).digest()
        if digest in seen or (shape is not None and shape != x.shape):
            raise ValueError("Repeated or incompatible planes")
        shape = x.shape
        seen.add(digest)
        values.append(edge_spread(x, spacing_mm))
    if not values:
        raise ValueError("No planes")
    return EdgeSpread(float(np.median([v.local for v in values])),
                      float(np.median([v.global_native for v in values])))


def challenge_summary(pairs, *, expected, seed):
    """Assess known perturbations without giving ungraded originals clinical labels.

    Require one unchanged and one challenged acquisition per person.
    Represent missing scores *and* flags by NaN. The success rule is the
    paired research benchmark, never an estimate of clinical accuracy.
    """
    fields = ["person", "perturbed", "score", "flag"]
    frame = pd.DataFrame(pairs)[fields].copy()
    frame.columns = ["sub", "motion", "audit_score", "audit_flag"]
    stats = paired_transfer_summary(frame, expected=expected, seed=seed)
    for old, new in [("sensitivity", "perturbation_flagged"), ("specificity", "unchanged_retained"),
                     ("cutoff_pass", "challenge_pass")]:
        if old in stats:
            stats[new] = stats.pop(old)
    return stats
