"""Held-out prediction across diffusion acquisitions in competing physical frames."""
from dataclasses import dataclass

import numpy as np

from .diffusion_trace import rigid_angle
from .directional_quality import centered_products

MODELS = ("anatomy", "scanner", "order")


def _unit(vectors):
    g = np.asarray(vectors, float)
    if (g.ndim != 2 or g.shape[0] != 3 or not g.shape[1] or not np.isfinite(g).all()
            or np.any(np.abs(np.linalg.norm(g, axis=0)-1.) > .01)):
        raise ValueError("Expected 3 by N unit gradients on a nonzero shell")
    return g/np.linalg.norm(g, axis=0)


def fsl_to_ras(vectors, affine):
    """Map FSL image-frame axes into physical RAS for a known native acquisition."""
    a = np.asarray(affine, float)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0., 0., 0., 1.], rtol=0, atol=1.e-6)):
        raise ValueError("Expected physical NIfTI affine")
    scales = np.linalg.norm(a[:3, :3], axis=0)
    if np.any(scales <= 0):
        raise ValueError("Invalid spatial axes")
    axes = a[:3, :3]/scales
    if not np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1.e-4):
        raise ValueError("Sheared gradient reference")
    if np.linalg.det(axes) > 0:
        axes[:, 0] *= -1
    return _unit(axes @ _unit(vectors))


def axis_distances(first, second):
    """Acute axis separations in degrees, insensitive to gradient sign."""
    u, v = _unit(first), _unit(second)
    if u.shape != v.shape:
        raise ValueError("Direction tables have different lengths")
    return np.degrees(np.arccos(np.clip(np.abs((u*v).sum(0)), 0., 1.)))


@dataclass(frozen=True)
class GradientFrames:
    """Columns stay in acquired order. Baselines are excluded from this table."""
    anatomy: np.ndarray
    scanner: np.ndarray

    @classmethod
    def from_native(cls, original, corrected, grid, to_anatomy):
        rotation = np.asarray(to_anatomy, float)
        rigid_angle(rotation)
        scanner = fsl_to_ras(original, grid)
        common = rotation @ fsl_to_ras(corrected, grid)
        if scanner.shape != common.shape:
            raise ValueError("Original and rotated gradients differ in size")
        return cls(common, scanner)

    def designs(self):
        a, s = centered_products(self.anatomy), centered_products(self.scanner)
        if a.shape != s.shape:
            raise ValueError("Gradient frames must match")
        t = (np.arange(len(a))+.5)/len(a)
        phase = 2.*np.pi*t
        x = np.column_stack((t, np.sin(phase), np.cos(phase), np.sin(2*phase), np.cos(2*phase)))
        return dict(anatomy=a, scanner=s, order=x-x.mean(0))


def spatial_contrast(shell, baselines):
    """Construct spatial and angular contrasts on the same physical sample rows."""
    y, ref = np.asarray(shell, float), np.asarray(baselines, float)
    if (y.ndim != 2 or len(y) < 2 or ref.ndim != 2 or len(ref) != len(y) or not ref.shape[1]
            or y.shape[1] < 7 or not np.isfinite(y).all() or not np.isfinite(ref).all()):
        raise ValueError("Invalid paired shell or baseline inputs")
    level = np.median(ref, axis=1)
    if np.any(level <= 0):
        raise ValueError("Nonpositive baseline")
    z = y/level[:, None]
    z -= z.mean(0)
    return z-z.mean(1, keepdims=True)


def training_precision(n, *, noise=None, motion=None):
    """Relative precisions for training only. Inputs are strictly frame-aligned."""
    w = np.ones(n)
    if noise is not None:
        scale = np.asarray(noise, float)
        if scale.shape != (n,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Need a positive noise measurement per frame")
        w *= (np.median(scale)/np.maximum(scale, np.median(scale)))**2
        w = np.maximum(.05, w)
    if motion is not None:
        shifts = np.asarray(motion, float)
        if shifts.shape != (n,) or not np.isfinite(shifts).all() or np.any(shifts < 0):
            raise ValueError("Need a nonnegative motion measure per frame")
        w /= 1.+(shifts/.5)**2
    return w


def predict_contrast(source, destination, y, weights):
    """Fit only the source and evaluate on destination design rows."""
    x, test, data, w = (np.asarray(a, float) for a in (source, destination, y, weights))
    if (x.ndim != 2 or test.ndim != 2 or x.shape[1] != test.shape[1] or data.ndim != 2
            or data.shape[1] != len(x) or w.shape != (len(x),) or np.any(w <= 0)
            or not all(np.isfinite(a).all() for a in (x, test, data, w))):
        raise ValueError("Training frames and design must agree")
    # A free intercept handles nonuniform training precision. Center test predictions.
    x = x-np.average(x, weights=w, axis=0)
    centered = data-np.average(data, axis=1, weights=w)[:, None]
    normal = (x.T*w) @ x+.25*np.eye(x.shape[1])
    coefficients = np.linalg.solve(normal, (x.T*w) @ centered.T)
    return ((test-test.mean(0)) @ coefficients).T


def classify(scores):
    if set(scores) != set(MODELS) or not np.isfinite(list(scores.values())).all():
        raise ValueError("Missing or invalid prediction score")
    winner, second, _ = sorted(MODELS, key=scores.get, reverse=True)
    margin = scores[winner]-max(0., scores[second])
    return winner if scores[winner] >= .05 and margin >= .02 else "unresolved"


def compare_frames(first, second, *, precision=None):
    """Compare both directions of transfer on identical held-out observations.

    Each acquisition is (GradientFrames, normalized spatial contrast). Sample
    order must already correspond between visits. A null contrast is unresolved.
    """
    a, b = first[0].designs(), second[0].designs()
    u, v = np.asarray(first[1], float), np.asarray(second[1], float)
    if (u.ndim != 2 or v.ndim != 2 or len(u) == 0 or len(u) != len(v)
            or u.shape[1] != len(a["anatomy"]) or v.shape[1] != len(b["anatomy"])):
        raise ValueError("Mismatched locations or frame counts")
    wa, wb = precision if precision is not None else (np.ones(u.shape[1]), np.ones(v.shape[1]))
    total = np.sum(u*u)+np.sum(v*v)
    scores = {}
    for key in MODELS:
        to_b = predict_contrast(a[key], b[key], u, wa)
        to_a = predict_contrast(b[key], a[key], v, wb)
        sse = np.sum((u-to_a)**2)+np.sum((v-to_b)**2)
        scores[key] = float(1.-sse/total) if total > np.finfo(float).eps else 0.
    return scores
