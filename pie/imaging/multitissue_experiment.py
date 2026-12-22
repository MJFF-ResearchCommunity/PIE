"""Research arms for directional tissue separation on observed or generated MRI."""
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from . import regional_phantom as ph
from .anatomical_phantom import STARTS
from .multitissue import multitissue_signal
from .nigral_joint import ARMS, RegionalComparison, failure, unavailable
from .regional_relaxometry import fit_native_water
from .regional_signal import UnresolvedRegion

NEW = ("multitissue", "stationary")
METHODS = (*NEW, *ARMS)
SEED = 2026122240


class TractVariation:
    """Case-specific curved boundary and independent tract tensor orientation.

    No estimator uses this class. Noise is paired across interventions, never
    across visits. The negative control keeps all non-tract variation.
    """
    conditions = ("challenge", "negative")
    starts = {"challenge": STARTS, "negative": ("qsm",)}

    def __init__(self, case, side):
        self.case, self.side = case, side
        self.index = 20000+case
        rng = np.random.default_rng([SEED, case, side, 0])
        self.axes = Rotation.random(random_state=rng).as_matrix()
        self.rotation = Rotation.random(random_state=rng).as_matrix()
        self.phase = rng.uniform(-np.pi, np.pi)
        self.amplitude = rng.uniform(.8, 2.4)
        self.offset = rng.uniform(-1.5, 1.5)

    def mask(self, x, y, z):
        a, _, c = self.axes
        u = a[0]*x+a[1]*y+a[2]*z
        height = c[0]*x+c[1]*y+c[2]*z
        return height < self.offset+self.amplitude*np.sin(.55*u+self.phase)

    def noise(self, visit):
        return np.random.default_rng([SEED, self.case, self.side, 1, visit])

    def responses(self, scene, condition):
        if condition not in self.conditions:
            raise ValueError("Unknown challenge condition")
        signals = ph.curves(scene, 1, 90.)
        if condition == "negative":
            signals[:, 4:6] = signals[:, 2:4]
        else:
            independent = ph.curves(replace(scene, rotation=self.rotation), 1, 90.)
            signals[:, 4:6] = independent[:, 4:6]
        return signals


def rejected(reason):
    return dict(failure(reason), active=None, strengths=None)


class MultitissueComparison(RegionalComparison):
    """All five estimators on the same fixed sampling box and recordings."""

    @staticmethod
    def unavailable(reason):
        return dict(unavailable(reason), **{name: rejected(reason) for name in NEW})

    def measure_scan(self, data, scale):
        return self._compare(data, .035*scale, None)

    def measure(self, data, *, noise_sd):
        return self._compare(data, noise_sd, noise_sd)

    def _compare(self, data, control_noise, training_noise):
        result = super().measure(data, noise_sd=control_noise)
        if not np.isfinite(data).all():
            return self.unavailable("signal")
        for name in NEW:
            try:
                m = multitissue_signal(self.prior, data, self.b, move=name == NEW[0],
                                       noise_sd=training_noise)
            except UnresolvedRegion as exc:
                result[name] = rejected(str(exc))
                continue
            fit, reason = fit_native_water(m.signal, self.b, self.v, echo_ms=self.echo,
                                           noise_sd=m.noise_sd)
            result[name] = dict(fraction=fit.fraction if fit else None, reason=reason,
                                boundary=fit.boundary if fit else False, limits=m.limits,
                                offset=m.adjustments[:, :3].mean(0).tolist(),
                                active=m.active, strengths=m.strengths.tolist())
        return result
