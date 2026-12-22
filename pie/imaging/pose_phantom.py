"""Paired object rotations, gradient permutations and independent instrument traces."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from .coordinate_transfer import GradientFrames, compare_frames, spatial_contrast, training_precision
from .regional_phantom import encoding

ANGLES = (0, 5, 15, 30, 60)
SOURCES = ("anatomy", "scanner", "order", "null", "mixture")
SEED = 2026122257
CONDITIONS = ("pristine", "ignored", "rotations", "noise", "motion", "both")


def _axis(rng):
    x = rng.normal(size=3)
    return x/np.linalg.norm(x)


def _stream(case, stream):
    return np.random.default_rng([SEED, case, stream])


def _magnitude(signal, re, im, sd):
    return np.hypot(signal+sd*re, sd*im)


class PoseExperiment:
    """Common random numbers keep the experimental changes paired within a scene."""

    def __init__(self, case):
        if case not in range(100):
            raise ValueError("Unknown scene")
        self.case = case
        rng = _stream(case, 1)
        self.axis = _axis(rng)
        self.rotation = Rotation.random(random_state=rng).as_matrix()
        self.turn = _axis(rng)
        self.grid = encoding()[1][:, -32:]
        self.permutation = rng.permutation(32)
        self.phase = rng.uniform(0., 2.*np.pi)
        x, y = np.indices((12, 10)).reshape(2, -1)
        # The spatial band stays fixed even for the scanner artifact, isolating
        # identifiability from angular variation without any registration cues.
        self.band = np.clip(5.5+1.5*np.sin(self.phase+.6*y)-x, 0., 1.)
        self.time = .19*np.cos(2.*np.pi*(np.arange(32)+.5)/32+self.phase)
        self.real, self.imag = rng.normal(size=(2, 2, 120, 32))
        self.b0 = _magnitude(1., *rng.normal(size=(2, 2, 120, 6)), .035)

    def frames(self, angle, reorder):
        if angle not in ANGLES or type(reorder) is not bool:
            raise ValueError("Unknown rotation or acquisition order")
        rotation = Rotation.from_rotvec(np.deg2rad(angle)*self.turn).as_matrix()
        g = self.grid[:, self.permutation] if reorder else self.grid
        return (GradientFrames(self.rotation @ self.grid, self.grid),
                GradientFrames(rotation @ self.rotation @ g, g))

    def _pattern(self, source, frames):
        def response(g):
            return np.exp(-1.5*(.38+1.12*(self.axis @ g)**2))-.34

        # At pose zero the two candidate physical patterns are exactly matched.
        tissue = response(frames.anatomy)
        scanner = response(self.rotation @ frames.scanner)
        options = dict(anatomy=tissue, scanner=scanner, mixture=.5*(tissue+scanner),
                       order=self.time, null=np.zeros(32))
        return .34+np.outer(self.band, options[source])

    def _observation(self, source, frames, j):
        clean = self._pattern(source, frames)
        y = _magnitude(clean, self.real[j], self.imag[j], .035)
        return frames, spatial_contrast(y, self.b0[j])

    def interventions(self):
        records = []
        for angle in ANGLES:
            for reorder in (False, True):
                frames = self.frames(angle, reorder)
                scores = {}
                for name in SOURCES:
                    first, second = [self._observation(name, f, i) for i, f in enumerate(frames)]
                    scores[name] = compare_frames(first, second)
                records.append(dict(angle=angle, reordered=reorder, scores=scores))
        return records

    def _disturbance(self, pose, j):
        rng, sensor = _stream(self.case, 10+j), _stream(self.case, 20+j)
        n = pose.anatomy.shape[1]
        # An independent variation in receiver scale and sparse head movements.
        sd = .035*(1.+2.*(_axis(rng) @ pose.scanner)**2)
        shift = rng.uniform(.02, .35, n)
        moving = rng.choice(n, size=7, replace=False)
        shift[moving] += rng.uniform(.65, 1.85, len(moving))
        axes = rng.normal(size=(n, 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        turns = Rotation.from_rotvec(axes*np.deg2rad(5.*shift[:, None]))
        corrected = GradientFrames(turns.apply(pose.anatomy.T).T, pose.scanner)
        attenuation = 1.-.6*np.minimum(1., (shift/1.5)**2)
        signal = self._pattern("anatomy", corrected)*attenuation
        y = _magnitude(signal, self.real[j], self.imag[j], sd)
        # Real Gaussian noise-only channels share the injected variance, not
        # the random draws used to create magnitude images.
        noise = (sensor.normal(size=(128, n))*sd).std(0, ddof=1)
        motion = np.maximum(0., shift+sensor.normal(0., .06, n))
        quality = {k: training_precision(n, noise=noise if k in ("noise", "both") else None,
                                          motion=motion if k in ("motion", "both") else None)
                   for k in ("noise", "motion", "both")}
        diagnostics = dict(noise=float(spearmanr(sd, noise).statistic),
                           motion=float(spearmanr(shift, motion).statistic))
        return corrected, spatial_contrast(y, self.b0[j]), quality, diagnostics

    def disturbance(self):
        poses = self.frames(60, True)
        ref = [self._observation("anatomy", f, i) for i, f in enumerate(poses)]
        a, b = [self._disturbance(f, j) for j, f in enumerate(poses)]
        scores = dict(pristine=compare_frames(*ref),
                      ignored=compare_frames((poses[0], a[1]), (poses[1], b[1])),
                      rotations=compare_frames(a[:2], b[:2]))
        for k in ("noise", "motion", "both"):
            scores[k] = compare_frames(a[:2], b[:2], precision=(a[2][k], b[2][k]))
        return dict(scores=scores, agreement=[a[3], b[3]])


def simulate_pair(case):
    scene = PoseExperiment(case)
    return dict(case=case, interventions=scene.interventions(), disturbance=scene.disturbance())
