"""Class-conditional uncertainty for continuous mixtures of two angular sources."""
from dataclasses import dataclass
from math import ceil

import numpy as np

from .mixed_frames import _pairs
from .regional_signal import UnresolvedRegion


CLASSES = ("silent", "anatomy", "scanner", "mixed")


@dataclass(frozen=True)
class AmplitudeRange:
    """Allowed nonzero totals and the anatomical share among mixtures."""
    low: float = .08
    high: float = .16
    minimum: float = .25
    maximum: float = .75

    def __post_init__(self):
        if (not np.isfinite([self.low, self.high, self.minimum, self.maximum]).all()
                or not 0. < self.low < self.high or not 0. < self.minimum < self.maximum < 1.):
            raise ValueError("Invalid amplitude or mixture bounds")

    def distance(self, values, label):
        """Euclidean distance to a point, line segment or filled convex region."""
        a = _pairs(values, 2)
        if label == "silent":
            return np.linalg.norm(a, axis=1)
        if label in ("anatomy", "scanner"):
            i = int(label == "scanner")
            return np.hypot(a[:, i]-a[:, i].clip(self.low, self.high), a[:, 1-i])
        if label != "mixed":
            raise ValueError("Unknown source label")
        total = a.sum(axis=1)
        inside = ((total >= self.low) & (total <= self.high)
                  & (a[:, 0] >= total*self.minimum) & (a[:, 0] <= total*self.maximum))
        vertices = np.asarray([[s*r, s*(1-r)] for s, r in
                               ((self.low, self.minimum), (self.low, self.maximum),
                                (self.high, self.maximum), (self.high, self.minimum))])
        lines = np.roll(vertices, -1, axis=0)-vertices
        delta = a[:, None, :]-vertices
        u = (delta*lines).sum(axis=2)/(lines*lines).sum(axis=1)
        edge = np.linalg.norm(delta-u.clip(0., 1.)[:, :, None]*lines, axis=2).min(axis=1)
        return np.where(inside, 0., edge)

    def calibrate(self, observations, coverage=.9):
        """Use one independent observation per case per class for calibration."""
        if not 0. < coverage < 1. or set(observations) != set(CLASSES):
            raise ValueError("Require all four classes")
        radii = {}
        for name in CLASSES:
            score = self.distance(observations[name], name)
            rank = ceil((len(score)+1)*coverage)
            if rank > len(score):
                raise UnresolvedRegion("insufficient_calibration")
            radii[name] = float(np.sort(score)[rank-1])
        return radii

    def compatible(self, pair, radii):
        if set(radii) != set(CLASSES) or any(not np.isscalar(x) or not np.isfinite(x) or x < 0
                                            for x in radii.values()):
            raise ValueError("Unusable amplitude calibration")
        a = _pairs(pair, 1)
        return tuple(k for k in CLASSES if self.distance(a[None, :], k)[0] <= radii[k])
