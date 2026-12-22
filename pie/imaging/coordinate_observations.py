"""Physical sample correspondence and auxiliary quality channels for repeat diffusion MRI."""
from dataclasses import dataclass

from nibabel.affines import apply_affine
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import spearmanr

from .coordinate_transfer import (GradientFrames, MODELS, axis_distances, compare_frames,
                                  spatial_contrast, training_precision)
from .diffusion_trace import rigid_angle
from .directional_quality import shell_quality
from .nigral_sampling import _affine, _rigid
from .posterior_map import posterior_map
from .regional_signal import UnresolvedRegion


def background_scale(volume):
    """Raw corner MAD across all eight blocks. Masked backgrounds are unavailable."""
    y = np.asarray(volume)
    if y.ndim != 3 or min(y.shape) < 10:
        raise ValueError("Need a three-dimensional raw image")
    indices = [np.r_[0:n//10, n-n//10:n] for n in y.shape]
    values = np.asarray(y[np.ix_(*indices)], float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite background")
    valid = values[values > 0]
    if valid.size < max(100, values.size/2):
        return None
    spread = 1.4826*np.median(np.abs(valid-np.median(valid)))
    return float(spread) if spread > 0 else None


def baseline_fluctuation(values):
    """Robust scale from differences between successive b0 frames only."""
    y = np.asarray(values, float)
    if y.ndim != 2 or len(y) < 2 or y.shape[1] < 2 or not np.isfinite(y).all() or np.median(y) <= 0:
        raise ValueError("Need repeated positive baseline measurements")
    diff = np.diff(y, axis=1)
    centered = diff-np.median(diff, axis=0)
    return float(1.4826*np.median(np.abs(centered))/(np.sqrt(2.)*np.median(y)))


def rank_association(x, y, *, required=20):
    a, b = np.asarray(x, float), np.asarray(y, float)
    if a.ndim != 1 or b.shape != a.shape or required < 3:
        raise ValueError("Need matching series")
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < required or np.ptp(a[keep]) == 0 or np.ptp(b[keep]) == 0:
        return None
    return float(spearmanr(a[keep], b[keep]).statistic)


@dataclass(frozen=True)
class LocalSeries:
    """Ordered rectangular block, in shared anatomical RAS coordinates."""
    shape: tuple
    grid: np.ndarray
    data: np.ndarray
    outside: np.ndarray

    def __post_init__(self):
        _affine(self.grid)
        if (len(self.shape) != 3 or min(self.shape) < 2 or self.data.ndim != 2
                or len(self.data) != np.prod(self.shape) or not np.isfinite(self.data).all()
                or self.outside.shape != (len(self.data),) or not np.isfinite(self.outside).all()
                or np.any((self.outside < 0) | (self.outside > 1))):
            raise ValueError("Invalid neighborhood design")

    @property
    def center(self):
        return apply_affine(self.grid, (np.asarray(self.shape)-1.)/2.)

    def interpolate(self, points):
        coords = apply_affine(np.linalg.inv(self.grid), points)
        axes = tuple(np.arange(n) for n in self.shape)
        values = np.column_stack((self.outside, self.data)).reshape(*self.shape, -1)
        interpolator = RegularGridInterpolator(axes, values, bounds_error=False, fill_value=np.nan)
        return interpolator(coords)


def common_series(first, second, *, radius_mm=None):
    """Symmetric midpoint lattice, no interpolation beyond either measured box."""
    if radius_mm is not None and (not np.isfinite(radius_mm) or radius_mm <= 0):
        raise ValueError("Invalid common physical radius")
    origin = (first.center+second.center)/2
    # Cover the entire intersection even when the two native boxes are oblique.
    extent = min(np.linalg.norm(a.grid[:3, :3], axis=0) @ (np.asarray(a.shape)-1)/2
                 for a in (first, second))
    radius = int(np.ceil((extent+np.linalg.norm(first.center-second.center)/2)/2))
    if radius > 32:
        raise ValueError("Implausibly distant neighborhoods or invalid units")
    offsets = np.arange(-radius, radius+1)*2.
    xyz = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 3)
    points = origin+xyz
    # Reject out-of-box positions before interpolating all the frame values.
    for a in (first, second):
        if radius_mm is not None:
            points = points[np.linalg.norm(points-a.center, axis=1) <= radius_mm]
        uvw = apply_affine(np.linalg.inv(a.grid), points)
        points = points[np.all((uvw >= 0.) & (uvw <= np.asarray(a.shape)-1), axis=1)]
    if len(points) < 24:
        raise UnresolvedRegion("overlap")
    x, y = first.interpolate(points), second.interpolate(points)
    keep = (x[:, 0] >= .95) & (y[:, 0] >= .95)
    if keep.sum() < 24:
        raise UnresolvedRegion("outside_support")
    return x[keep, 1:], y[keep, 1:]


def local_series(sample, side):
    grid, tx = sample["grid"], _rigid(sample["to_source"])
    region = posterior_map(sample["patch"], sample["source_grid"], side, tx)
    idx = region.voxels(grid, sample["shape"])
    if not np.array_equal(idx, sample[f"indices{side}"]):
        raise ValueError("Neighborhood changed")
    shape = (7, 7, 5)
    if not np.array_equal(idx, idx[0]+np.indices(shape).reshape(3, -1).T):
        raise ValueError("Unexpected voxel order")
    prior, _, _ = region.design(idx, grid)
    origin = np.eye(4)
    origin[:3, 3] = idx[0]
    return LocalSeries(shape, tx @ grid @ origin, sample[f"signal{side}"], prior.base[:, 2])


@dataclass(frozen=True)
class Acquisition:
    axes: GradientFrames
    raw: np.ndarray
    rotation: np.ndarray
    blocks: tuple
    b: np.ndarray
    background: list
    motion: dict

    @property
    def high(self):
        return self.b == self.b.max()

    def diagnostics(self):
        dispersion, reference = [], []
        for block in self.blocks:
            y = block.data
            planes = np.indices(block.shape)[2].ravel()
            base = y[:, self.b == 0]
            reference.append(baseline_fluctuation(base))
            info = shell_quality(y[:, self.high], self.axes.anatomy, planes, baseline=np.median(base))
            dispersion.append(info.dispersion)
        spread = np.mean(dispersion, axis=0)
        channels = dict(background=self.background, **self.motion)
        associations = {k: rank_association(spread, signal) for k, signal in channels.items()}
        return dict(scale=float(np.median(spread)), b0=float(np.mean(reference)),
                    associations=associations, background=self.background, motion=self.motion,
                    dispersion=spread.tolist())

    def precisions(self):
        n = self.axes.anatomy.shape[1]
        out = dict(primary=training_precision(n))
        ok = all(v is not None for v in self.background)
        if ok:
            out["noise"] = training_precision(n, noise=self.background)
        if "translation" in self.motion:
            shift = self.motion["translation"]
            out["motion"] = training_precision(n, motion=shift)
            if ok:
                out["both"] = training_precision(n, noise=self.background, motion=shift)
        return out


def evaluate_pair(a, b, *, radius_mm=None, include_diagnostics=True):
    """Perform all comparisons on identical anatomical points and test data."""
    sides = []
    wa, wb = a.precisions(), b.precisions()
    for x, y in zip(a.blocks, b.blocks, strict=True):
        try:
            u, v = common_series(x, y, radius_mm=radius_mm)
            if any(np.any(np.median(z[:, acq.b == 0], axis=1) <= 0) for z, acq in ((u, a), (v, b))):
                raise UnresolvedRegion("baseline")
        except UnresolvedRegion as exc:
            sides.append(dict(reason=str(exc)))
            continue
        first = (a.axes, spatial_contrast(u[:, a.high], u[:, a.b == 0]))
        second = (b.axes, spatial_contrast(v[:, b.high], v[:, b.b == 0]))
        fits = {k: compare_frames(first, second, precision=(wa[k], wb[k])) for k in wa if k in wb}
        sides.append(dict(samples=len(u), fits=fits))
    if len(sides) != 2:
        raise ValueError("Expected a bilateral pair")
    paired = {}
    if all("fits" in side for side in sides):
        for k in sides[0]["fits"]:
            paired[k] = {m: float(np.mean([s["fits"][k][m] for s in sides])) for m in MODELS}
    return dict(pose=rigid_angle(b.rotation @ a.rotation.T), sides=sides, scores=paired,
                scanner=float(np.median(axis_distances(a.axes.scanner, b.axes.scanner))),
                image=float(np.median(axis_distances(a.raw, b.raw))),
                visits=[a.diagnostics(), b.diagnostics()] if include_diagnostics else None)
