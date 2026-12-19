"""Opt-in calibration of protocol-specific MRI motion review thresholds.

The calibration sample must be independent of score fitting and evaluation.
These research flags never change exclusion, eligibility or clinical care.
"""
from dataclasses import dataclass, field
from hashlib import sha256

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _ids(keys):
    s = pd.Series(list(keys), dtype="string")
    if s.empty or s.isna().any() or s.str.strip().eq("").any():
        raise ValueError("Need complete participant identifiers")
    return s.str.strip().tolist()


def _protocol(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Specify a protocol including the score version")
    return value.strip()


def _scores(values, keys):
    x = np.asarray(values, dtype=float)
    if x.shape != (len(keys),) or not np.isfinite(x).all():
        raise ValueError("Need one finite score per observation")
    return x


@dataclass(frozen=True)
class ReviewThreshold:
    """Upper tolerance limit on reference scores. Ties remain unflagged."""
    protocol: str
    cutoff: float
    rank: int
    n: int
    target_specificity: float
    tolerance: float
    violation_bound: float
    _excluded: frozenset = field(repr=False)

    def apply(self, scores, people, *, protocol):
        ids = _ids(people)
        if _protocol(protocol) != self.protocol:
            raise ValueError("Threshold belongs to a different protocol or score")
        if self._excluded.intersection(ids):
            raise ValueError("A fitting or calibration person entered evaluation")
        return _scores(scores, ids) > self.cutoff


def calibrate_review(reference_scores, people, *, protocol, fitted_people=(),
                     specificity=.90, tolerance=.05):
    """Estimate the lowest admissible cutoff using one new reference per person.

    The binomial tail bounds the probability over calibration samples that the
    false-positive rate exceeds 1 - specificity. Requires exchangeable reference
    observations and a fixed independent score. Insufficient data raise an error.
    """
    name = _protocol(protocol)
    keys = _ids(people)
    training = list(fitted_people)
    used = frozenset(_ids(training)) if training else frozenset()
    n = len(keys)
    if n != len(set(keys)) or used.intersection(keys):
        raise ValueError("Reference people must be unique and separate from fitting")
    if not (0 < specificity < 1 and 0 < tolerance < 1):
        raise ValueError("Specificity and tolerance must be between zero and one")
    values = _scores(reference_scores, keys)
    # For the kth ascending score P(Bin(n, specificity) >= k) bounds violation.
    bounds = binom.sf(np.arange(n), n, specificity)
    eligible = np.flatnonzero(bounds <= tolerance)
    if not len(eligible):
        raise ValueError("Too few independent references for requested error control")
    k = int(eligible[0])
    return ReviewThreshold(name, float(np.sort(values)[k]), k + 1, n, float(specificity),
                           float(tolerance), float(bounds[k]), used.union(keys))


def _entropy(values, bins):
    hist = np.histogram(values, bins=bins, range=(0, 1))[0]
    p = hist[hist > 0] / hist.sum()
    return float(-p @ np.log(p))


def _concentration(gradient):
    relative = gradient / max(gradient.mean(), 1.e-12)
    nz = relative[relative > 0]
    return float(nz @ np.log(nz) / len(gradient))


def slice_motion_features(image):
    """In-plane reference-free measurements and private voxel identity for a 2D slice.

    Accept NIfTI images with two spatial dimensions or a singleton third axis.
    Slice spacing and the through-plane gap do not enter the calculation. Reject
    an actual 3D volume. Axis exchanges and reflections preserve the features.
    """
    if len(image.shape) not in (2, 3) or (len(image.shape) == 3 and image.shape[2] != 1):
        raise ValueError("Expected one in-plane MRI slice")
    if min(image.shape[:2]) < 32 or image.header.get_xyzt_units()[0] not in ("unknown", "mm"):
        raise ValueError("Unsupported 2D geometry")
    spacing = np.linalg.norm(image.affine[:3, :2], axis=0)
    if (not np.isfinite(image.affine).all() or (spacing < .1).any() or (spacing > 3).any()
            or not np.allclose((image.affine[:3, :2]/spacing).T @ (image.affine[:3, :2]/spacing),
                               np.eye(2), atol=.001)):
        raise ValueError("Invalid in-plane spacing or orientation")
    x = np.ascontiguousarray(np.asarray(image.dataobj).squeeze(), dtype="<f4")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite slice")
    digest = sha256(memoryview(x).cast("B")).hexdigest()
    h, w = x.shape
    u, v = np.ogrid[-1:1:complex(h), -1:1:complex(w)]
    center = (u*u + v*v) <= .82**2
    low, high = np.percentile(x[center], [.5, 99.5])
    if high <= low:
        raise ValueError("Flat slice")
    y = np.clip((x.astype(float) - low) / (high - low), 0., 1.)
    # Work inside the head. Avoid using black borders or identifying overlays.
    core = ndimage.binary_erosion(center & (y > .12), iterations=2)
    if core.sum() < 128:
        raise ValueError("Insufficient in-plane signal")
    gx, gy = np.gradient(y, *spacing)
    g = np.hypot(gx[core], gy[core])
    if g.mean() < 1.e-9:
        raise ValueError("No measurable edges")
    sm = ndimage.gaussian_filter(y, 1.5 / spacing)
    sx, sy = np.gradient(sm, *spacing)
    coarse = np.hypot(sx[core], sy[core])
    energy = np.array([(a[core] ** 2).mean() for a in (gx, gy)])
    ratio = (g.mean() + 1.e-8) / (coarse.mean() + 1.e-8)
    lap = sum(np.gradient(a, s, axis=i) for i, (a, s) in enumerate(zip((gx, gy), spacing)))
    m = ndimage.uniform_filter(y, 5)
    sd = np.sqrt(np.maximum(ndimage.uniform_filter(y*y, 5) - m*m, 0))
    # Short-lag changes under the two axis directions. Use no phase-encoding metadata.
    def change(axis, step):
        center_mask = core & np.roll(core, step, axis)
        if not center_mask.any():
            raise ValueError("Insufficient pixel support")
        return float(np.abs(y - np.roll(y, step, axis))[center_mask].mean())
    lag = np.array([(change(i, 1) + 1.e-8) / (change(i, 4) + 1.e-8) for i in (0, 1)])
    return dict(gradient_mean=float(g.mean()), gradient_95=float(np.percentile(g, 95)),
                gradient_tail=float(np.percentile(g, 99.5)/g.mean()),
                concentration=_concentration(g), gradient_energy=float(energy.sum()),
                directional_ratio=float(energy.min() / energy.max()),
                coarse_concentration=_concentration(coarse), fine_ratio=float(ratio),
                entropy=_entropy(y[core], 64),
                residual=float(np.abs(y - sm)[core].mean()),
                laplacian=float(np.abs(lap)[core].mean()),
                local_sd=float(np.median(sd[core])),
                lag_min=float(lag.min()), lag_max=float(lag.max())), digest


def slice_set_features(paths):
    """Summarize the available slices of one acquisition. Preserve identities privately."""
    rows = [slice_motion_features(nib.load(str(p))) for p in paths]
    if not rows:
        raise ValueError("Empty slice set")
    features, ids = zip(*rows)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate slice within acquisition")
    out = {}
    for name in sorted(features[0]):
        q1, med, q3 = np.percentile([r[name] for r in features], [25, 50, 75])
        out["median_" + name] = float(med)
        out["iqr_" + name] = float(q3 - q1)
    return out, ids


@dataclass(frozen=True)
class SliceMotionModel:
    """Fixed paired clinical score for one specified in-plane acquisition protocol."""
    protocol: str
    columns: tuple
    training: frozenset = field(repr=False)
    estimator: object = field(repr=False)

    def score(self, frame, people, *, protocol):
        keys = _ids(people)
        if _protocol(protocol) != self.protocol or self.training.intersection(keys):
            raise ValueError("Protocol mismatch or fitting person reused")
        x = _feature_matrix(frame, self.columns)
        return _scores(self.estimator.decision_function(x), keys)

    def calibrate(self, references, people, **options):
        keys = _ids(people)
        scores = self.score(references, keys, protocol=self.protocol)
        return calibrate_review(scores, keys, protocol=self.protocol,
                                fitted_people=self.training, **options)


MEASURES = ("gradient_mean", "gradient_95", "gradient_tail", "concentration",
            "gradient_energy", "directional_ratio", "coarse_concentration", "fine_ratio",
            "entropy", "residual", "laplacian", "local_sd", "lag_min", "lag_max")
SLICE_FEATURES = tuple(sorted(f"{summary}_{key}" for key in MEASURES for summary in ("median", "iqr")))


def _feature_matrix(frame, columns):
    if (not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or
            set(frame.columns) != set(columns) or not frame.index.is_unique):
        raise ValueError("Expected one row per acquisition and only registered features")
    values = frame[list(columns)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite measurements")
    return values


def fit_slice_review(frame, people, roles, *, protocol):
    """Fit the in-plane score using paired acquisition rows and explicit person IDs."""
    keys = _ids(people)
    x = _feature_matrix(frame, SLICE_FEATURES)
    labels = np.asarray(roles)
    if (len(keys) != len(x) or labels.shape != (len(x),) or not np.isin(labels, [0, 1]).all()
            or len(set(keys)) < 20 or len(keys) != 2*len(set(keys))
            or len(set(zip(keys, labels))) != len(keys)):
        raise ValueError("Expected paired acquisitions for each fitting person")
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=1., solver="lbfgs", max_iter=2000, tol=1.e-8))
    model.fit(x, labels.astype(int))
    if model[-1].n_iter_.max() >= 2000:
        raise ValueError("Calibration model failed to converge")
    return SliceMotionModel(_protocol(protocol), SLICE_FEATURES, frozenset(keys), model)
