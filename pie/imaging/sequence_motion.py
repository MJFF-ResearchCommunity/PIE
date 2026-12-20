"""Protocol-specific reference ranks and scoring of thick-slice brain MRI.

Opt-in research measurements. Marginal conformal error control is different
from the calibration-set guarantee in motion_calibration.calibrate_review.
"""
from dataclasses import dataclass, field
from hashlib import sha256

import nibabel as nib
import numpy as np
from scipy.stats import binom

from .motion_artifacts import ARTIFACT_FEATURES, artifact_slice_features
from .motion_calibration import _ids, _protocol, _scores


@dataclass(frozen=True)
class SequenceReference:
    """Upper-tail split conformal rank for a fixed single-acquisition score.

    The protocol must specify the site, acquisition and score version. Fitting
    people, reference people and evaluation people must be disjoint. A pair
    of evaluation scans may share an ID. Never use the mate as a predictor.
    """

    protocol: str
    alpha: float
    _reference: tuple = field(repr=False)
    _excluded: frozenset = field(repr=False)

    @property
    def n(self):
        return len(self._reference)

    @property
    def rank(self):
        """One-based cutoff rank among reference scores, in ascending order."""
        # Use the same discrete comparisons as apply, even at exact fractions.
        return self.n + 1 - int(np.count_nonzero(np.arange(1, self.n + 1) / (self.n + 1) <= self.alpha))

    @property
    def cutoff(self):
        return self._reference[self.rank - 1]

    @property
    def marginal_bound(self):
        return (self.n + 1 - self.rank) / (self.n + 1)

    @property
    def violation_bound(self):
        """Bound on chance a fitted rule exceeds alpha under iid sampling."""
        return float(binom.sf(self.rank - 1, self.n, 1 - self.alpha))

    def p_values(self, scores, people, *, protocol):
        """Include ties in the reference tail to avoid optimistic decisions."""
        keys = _ids(people)
        if _protocol(protocol) != self.protocol:
            raise ValueError("Reference belongs to a different protocol or model")
        if self._excluded.intersection(keys):
            raise ValueError("Reuse of fitting or calibration participants")
        values = _scores(scores, keys)
        less = np.searchsorted(self._reference, values, side="left")
        return (1 + self.n - less) / (self.n + 1)

    def apply(self, scores, people, *, protocol):
        return self.p_values(scores, people, protocol=protocol) <= self.alpha


def calibrate_sequence_ranks(reference_scores, people, *, protocol, fitted_people=(), alpha=.1):
    """Fit marginal review ranks on one independent reference per person.

    Only exchangeability of the calibration and future reference scores
    warrants the marginal bound. Use calibrate_review for tolerance limits
    at a specified confidence level. Never silently relax that requirement.
    """
    name = _protocol(protocol)
    keys = _ids(people)
    fitting = list(fitted_people)
    excluded = frozenset(_ids(fitting)) if fitting else frozenset()
    if len(set(keys)) != len(keys) or excluded.intersection(keys):
        raise ValueError("Require unique calibration people disjoint from fitting")
    if not 0 < alpha < 1:
        raise ValueError("Expected a false-positive budget strictly between zero and one")
    values = tuple(sorted(map(float, _scores(reference_scores, keys))))
    if 1 / (len(keys) + 1) > alpha:
        raise ValueError("Too few independent people for a finite conformal cutoff")
    return SequenceReference(name, float(alpha), values, excluded.union(keys))


def stack_artifact_features(image):
    """Adapt seven central planes of one native 2D stack to PIE's slice model.

    Use only for a known multi-slice 2D acquisition. A geometrically thick
    axis alone cannot establish the acquisition type. Preserve in-plane
    geometry, including when the stored slice axis comes first or second.
    Returns features and a private digest for whole-image duplicate checks.
    """
    if len(image.shape) != 3 or image.header.get_xyzt_units()[0] not in ("unknown", "mm"):
        raise ValueError("Expected a single 2D stack in millimetres")
    affine = image.affine
    if affine is None or not np.isfinite(affine).all():
        raise ValueError("Invalid stack affine")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Invalid voxel spacing")
    basis = affine[:3, :3] / spacing
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1.e-3):
        raise ValueError("Sheared acquisition")
    axis = int(np.argmax(spacing))
    plane = [i for i in range(3) if i != axis]
    if (spacing[axis] < 3 or spacing[axis] < 2 * max(spacing[plane])
            or image.shape[axis] < 7):
        raise ValueError("Need a thick-slice stack with at least seven slices")
    data = np.ascontiguousarray(image.dataobj, dtype="<f4")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite stack")
    digest = sha256(memoryview(data).cast("B")).hexdigest()
    data = np.moveaxis(data, axis, -1)
    transform = affine.copy()
    transform[:, :3] = affine[:, plane + [axis]]
    center = data.shape[2] // 2
    features, ids = [], set()
    for i in range(center - 3, center + 4):
        transform[:3, 3] = affine[:3, 3] + i * affine[:3, axis]
        row, key = artifact_slice_features(nib.Nifti1Image(data[:, :, i], transform))
        if key in ids:
            raise ValueError("Duplicate central slice")
        features.append(row)
        ids.add(key)
    names = sorted(features[0])
    values = np.array([[row[k] for k in names] for row in features])
    stats = np.percentile(values, [50, 90], axis=0)
    out = {f"{q}_{key}": float(v) for q, row in zip(("median", "upper"), stats)
           for key, v in zip(names, row)}
    if set(out) != set(ARTIFACT_FEATURES) or not np.isfinite(stats).all():
        raise ValueError("Changed feature definition")
    return out, digest
