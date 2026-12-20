"""Research-only single-acquisition motion review for 2D magnitude MRI.

Fit a separate model and reference tolerance limit for each acquisition protocol.
No filename, paired scan, through-plane ordering or reader grade is a predictor.
The score is an ordering statistic, not a calibrated probability of motion.
"""
from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import ExtraTreesClassifier

from .motion_calibration import (
    SliceMotionModel, _feature_matrix, _ids, _protocol, slice_motion_features,
)


def _line_irregularity(power):
    """Adjacent line-to-line jumps shared across oblique spatial frequencies."""
    # Average log power orthogonal to the candidate phase-encoding axis. This
    # reduces sensitivity to isolated bright frequencies and anatomical edges.
    lo, hi = len(power) // 16, 3 * len(power) // 8
    band = power[lo:hi, lo:hi]
    profile = np.mean(np.log(band + 1.e-12), axis=1)
    jump = np.abs(np.diff(profile, 2))
    return float(np.percentile(jump, 90)), float(np.median(jump))


def _directional_features(y, core, air):
    # Physical scales are in mm on the common, approximately 1 mm grid.
    sm = ndi.gaussian_filter(y, 1.6)
    residual = y - sm
    wy, wx = (np.hanning(n) for n in y.shape)
    fft = np.abs(np.fft.fft2((wy[:, None] * wx) * y)) ** 2
    # Average both signs of each frequency before testing an axis.
    rows, cols = (np.arange(n // 2) for n in y.shape)
    folded = (fft[rows] + fft[-rows]) / 2
    folded = (folded[:, cols] + folded[:, -cols]) / 2
    spectrum = [_line_irregularity(a) for a in (folded, folded.T)]
    features = {}
    for name, values in zip(("jump", "roughness"), zip(*spectrum)):
        features[name] = max(values)
        features[name + "_ratio"] = min(values) / max(max(values), 1.e-8)

    # Ghosts can raise local air intensity well above the noise in other
    # sectors. Normalize to the same scan rather than a scanner-specific unit.
    air_low, air_med, air_high = np.percentile(y[air], [15, 50, 95])
    features["air_tail"] = float((air_high - air_med) / (air_med + .005))
    features["air_spread"] = float((air_high - air_low) / (air_high + .005))
    features["air_roughness"] = float(np.median(np.abs(residual[air])) / (air_med + .005))
    features["air_contrast"] = float(air_high / (np.percentile(np.abs(residual[core]), 90) + .005))
    # Lag correlations of high-pass structure can reveal replicated edges.
    for label, mask in (("signal", core), ("air", air)):
        v = residual[mask]
        features[label + "_p90"] = float(np.percentile(np.abs(v), 90))
        features[label + "_level"] = float(np.percentile(y[mask], 90))
        edges = []
        for axis in (0, 1):
            a, m = np.moveaxis(residual, axis, 0), np.moveaxis(mask, axis, 0)
            correlations = []
            for lag in (2, 4, 8, 16, 24):
                good = m[:-lag] & m[lag:]
                if good.sum() < 32:
                    if lag == 2:
                        raise ValueError("Insufficient spatial support for motion review")
                    continue
                u, w = a[:-lag][good], a[lag:][good]
                denom = np.sqrt(np.sum(u*u) * np.sum(w*w))
                correlations.append(float(np.sum(u*w) / max(denom, 1.e-10)))
            edges.append(correlations)
        features[label + "_direction"] = abs(edges[0][0] - edges[1][0])
        features[label + "_echo"] = max(abs(v) for axis in edges for v in axis)
        features[label + "_distant"] = max((abs(v) for axis in edges for v in axis[1:]), default=0.)
    return features


def artifact_slice_features(image):
    """Return in-plane artefact measurements and the private voxel digest.

    Supply a single magnitude slice with genuine surrounding signal, before
    skull stripping. Avoid inferring quality from a constant exterior or frame.
    """
    # The original extractor checks image dimensionality, spacing, affine and
    # finite intensities. Its digest also detects duplicates across protocols.
    legacy, digest = slice_motion_features(image)
    x = np.asarray(image.dataobj, dtype=float).squeeze()
    spacing = np.linalg.norm(image.affine[:3, :2], axis=0)
    shape = np.rint(np.array(x.shape) * spacing).astype(int)
    if min(shape) < 64 or max(shape) > 512:
        raise ValueError("Unsupported in-plane field of view")
    # Low pass before resampling. Do not use pixel size, crop width, air
    # area, exact zeros or image shape as predictors.
    sigma = np.sqrt(np.maximum(.8**2 / spacing**2 - .25, 0.))
    y = ndi.zoom(ndi.gaussian_filter(x, sigma), shape / x.shape, order=1)
    a, b = (np.linspace(-1., 1., n) for n in y.shape)
    radius = np.hypot(a[:, None], b)
    scale = np.percentile(y[radius < .8], 99)
    if scale <= 0:
        raise ValueError("Expected magnitude MRI signal")
    y = np.clip(y / scale, 0., 1.5)
    smooth = ndi.gaussian_filter(y, 3.)
    core = (radius < .8) & (smooth > .2)
    # Use low-signal areas near the head, excluding the outer image frame
    # and any padded zero region. No assumption of a known encoding axis.
    air = (radius > .5) & (radius < .94) & (smooth < .15) & (y > 0)
    if core.sum() < 128 or air.sum() < 128:
        raise ValueError("Insufficient head or surrounding signal for motion review")
    return {**_directional_features(y, core, air),
            **{key: legacy[key] for key in _TEXTURE}}, digest


_TEXTURE = ("concentration", "coarse_concentration", "directional_ratio", "gradient_tail",
            "entropy", "fine_ratio", "lag_min", "lag_max")
_DIRECTION = ("jump", "roughness", "jump_ratio", "roughness_ratio")
_AIR = ("air_tail", "air_spread", "air_roughness", "air_contrast")
_LOCAL = tuple(f"{region}_{metric}" for region in ("signal", "air")
               for metric in ("p90", "level", "direction", "echo", "distant"))
ARTIFACT_FEATURES = tuple(sorted(f"{q}_{key}" for key in _TEXTURE + _DIRECTION + _LOCAL + _AIR
                                 for q in ("median", "upper")))


def artifact_features(paths):
    """Aggregate unordered slices of one acquisition with robust and upper quantiles."""
    rows = [artifact_slice_features(nib.load(str(path))) for path in paths]
    if not rows:
        raise ValueError("Empty slice set")
    measures, digests = zip(*rows)
    if len(set(digests)) != len(rows):
        raise ValueError("Repeated slice within an acquisition")
    values = np.array([[m[k] for k in sorted(m)] for m in measures])
    summaries = np.percentile(values, [50, 90], axis=0)
    out = {f"{q}_{k}": float(value) for q, row in zip(("median", "upper"), summaries)
           for k, value in zip(sorted(measures[0]), row)}
    return out, digests


@dataclass(frozen=True)
class _Votes:
    forest: ExtraTreesClassifier

    def decision_function(self, x):
        return self.forest.predict_proba(x)[:, 1]


def fit_artifact_review(frame, people, roles, *, protocol):
    """Learn a fixed nonlinear score from paired fitting acquisitions.

    Use SliceMotionModel.calibrate with fresh reference acquisitions before
    applying a cutoff. Each acquisition is scored independently at evaluation.
    """
    ids = _ids(people)
    name = _protocol(protocol)
    x = _feature_matrix(frame, ARTIFACT_FEATURES)
    labels = np.asarray(roles)
    if (len(ids) != len(x) or labels.shape != (len(x),) or not np.isin(labels, [0, 1]).all()
            or len(set(ids)) < 20 or len(ids) != 2 * len(set(ids))
            or len(set(zip(ids, labels))) != len(ids)):
        raise ValueError("Expected two acquisitions with opposite roles per fitting person")
    forest = ExtraTreesClassifier(n_estimators=384, min_samples_leaf=2, max_features="sqrt",
                                  n_jobs=1, random_state=20261219)
    forest.fit(x, labels.astype(int))
    return SliceMotionModel(name, ARTIFACT_FEATURES, frozenset(ids), _Votes(forest))
