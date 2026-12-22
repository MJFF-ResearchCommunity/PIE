"""Continuous synthetic posterior-region experiments. No patient data or fitted masks."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import ndtri
from scipy.stats import qmc

from .regional_signal import footprint_operator

SEED = 2026122201
CONDITIONS = ("favorable", "routine", "stress")
SHAPE = (7, 7, 5)
LATTICE = (31, 31, 31)
ORIGIN = -15.
SD = (.012, .035, .065)
BLUR = (.35, .45, .70)
STATES = ("original", "target", "neighbor")


@dataclass(frozen=True)
class Geometry:
    radii: np.ndarray
    rotation: np.ndarray
    center: np.ndarray
    bend: float


@dataclass(frozen=True)
class Anatomy(Geometry):
    phase: np.ndarray
    fraction: float
    tissue_ms: float
    water_ms: float


def stream(case, *keys):
    return np.random.default_rng([SEED, case, *keys])


def anatomy(case):
    rng = stream(case, 1)
    return Anatomy(rng.uniform([4.6, 3.2, 2.25], [5.4, 3.8, 2.75]),
                   Rotation.from_euler("xyz", rng.uniform(-25, 25, 3), degrees=True).as_matrix(),
                   np.zeros(3), rng.uniform(.35, 1.15), rng.uniform(-.5, .5, 3),
                   rng.uniform(.08, .30), rng.uniform(55, 95), rng.uniform(300, 1100))


def estimated_geometry(scene, case, condition):
    rng = stream(case, 2)
    v = rng.normal(size=3)
    offset = (0., .5, 1.)[condition]*v/np.linalg.norm(v)
    scale = 1.+(0., .04, .09)[condition]*rng.uniform(-1, 1, 3)
    return Geometry(scene.radii*scale, scene.rotation.copy(), scene.center+offset, scene.bend)


def regions(points, scene, *, split=False):
    """Bent ellipsoid plus tract, fluid and background. Split halves have equal volume."""
    x, y, z = np.moveaxis((points-scene.center) @ scene.rotation, -1, 0)
    a, b, c = scene.radii
    bent = z-scene.bend*((x/a)**2-.2)
    target = (x/a)**2+(y/b)**2+(bent/c)**2 <= 1.
    tract = (y+1.6+.18*x)**2+(z+2.6)**2 < 3.3**2
    fluid = y+.2*x+.15*z > 3.4
    codes = np.where(target, 0, np.where(fluid, 3, np.where(tract, 2, 1)))
    if split:
        # Keep the two target halves and two neighboring tissue subregions separate.
        return np.where(target, (x >= 0).astype(int), np.where(codes == 3, 6, 2*codes+(x >= 0)))
    return codes


def encoding():
    """Object-frame directions are common across echoes and slice orientations."""
    i = np.arange(32)
    z = (i+.5)/32
    a = np.pi*(3.-np.sqrt(5.))*i
    v = np.vstack((np.sqrt(1.-z*z)*np.cos(a), np.sqrt(1.-z*z)*np.sin(a), z))
    return np.repeat([0., 500., 1500.], [6, 32, 32]), np.column_stack([np.zeros((3, 6)), v, v])


def fraction_at_zero(scene):
    fast = scene.fraction*np.exp(90./scene.water_ms)
    return float(fast/(fast+(1-scene.fraction)*np.exp(90./scene.tissue_ms)))


def curves(scene, condition, echo):
    """Return state × subregion × encoding signals using direct tensor contractions."""
    b, g = encoding()
    f = scene.fraction
    frac = np.array([f, f, .11, .11, .06, .06, .87])
    fractions = np.tile(frac, (3, 1))
    fractions[1, :2] += .05
    fractions[2, 2:6] += .10
    eigen = np.array([[1.06, .73, .57]]*2+[[.89, .82, .71]]*2+[[.45, 1.47, .35]]*2+
                     [[1.15, 1.15, 1.15]])
    delta = (0., .06, .15)[condition]
    eigen *= (1.+delta*np.array([-1, 1, 1, -1, -1, 1, 0]))[:, None]
    tensors = (scene.rotation*eigen[:, None, :]) @ scene.rotation.T
    diffusivity = np.einsum("ik,nij,jk->nk", g, tensors, g)
    amplitude = np.array([1., 1., .92, .92, 1.06, 1.06, 1.42])
    t2 = np.array([scene.tissue_ms]*2+[85., 85., 68., 68., 110.])
    water_t2 = np.array([scene.water_ms]*2+[710.]*4+[1100.])
    tissue = np.exp(-.001*b*diffusivity+(90.-echo)/t2[:, None])
    fast = np.exp(-.003*b+(90.-echo)/water_t2[:, None])
    return amplitude[:, None]*(tissue+fractions[:, :, None]*(fast-tissue))


def geometry(phase, position, *, thick=False, view="base"):
    """Tilt voxel axes through the slice direction about the same physical center."""
    if view not in ("base", "repeat", "shift", "tilt_x", "tilt_y") or position not in (0, 1):
        raise ValueError("Unknown sampling geometry")
    pitch = np.array([2., 2., 3. if thick else 2.])
    rotation = np.eye(3)
    if view.startswith("tilt"):
        rotation = Rotation.from_euler(view[-1], 45 if view == "tilt_x" else -45,
                                       degrees=True).as_matrix()
    axes = rotation*pitch
    origin = pitch*(phase+np.array([0., 0., .5*(position+(view == "shift"))]))
    grid = np.eye(4)
    grid[:3, :3] = axes
    grid[:3, 3] = origin-axes @ ((np.array(SHAPE)-1)/2)
    xyz = np.indices(SHAPE).reshape(3, -1).T @ axes.T+grid[:3, 3]
    return xyz, grid


@lru_cache(maxsize=1)
def _integration():
    q = qmc.Sobol(6, scramble=True, seed=SEED).random_base2(8)
    return q[:, :3]-.5, ndtri(np.clip(q[:, 3:], 1.e-8, 1.-1.e-8))


def render(scene, centers, grid, condition, rng):
    """Area and slice averaging with blur, residual motion and a smooth warp."""
    cube, normal = _integration()
    radius = (0., .20, .55)[condition]
    delta = rng.normal(size=3)
    motion = radius*delta/np.linalg.norm(delta)
    phase = rng.uniform(-np.pi, np.pi)
    xyz = centers[:, None, :]+cube @ grid[:3, :3].T+BLUR[condition]*normal+motion
    xyz[:, :, 1] += radius*np.sin(.35*xyz[:, :, 0]+phase)*np.cos(.25*xyz[:, :, 2])
    ids = regions(xyz, scene, split=True)
    return np.column_stack([(ids == i).mean(1) for i in range(7)])


def observe(responses, fractions, sigma, rng, *, readout="magnitude"):
    """One noise realization shared only across controlled changes."""
    clean = fractions @ responses
    real, imag = rng.normal(0., sigma, (2, *clean.shape[1:]))
    if readout == "noise_free":
        return clean
    if readout == "real":
        return clean+real
    if readout != "magnitude":
        raise ValueError("Unknown readout")
    return np.hypot(clean+real, imag)


@lru_cache(maxsize=1)
def _lattice():
    return np.indices(LATTICE).reshape(3, -1).T+ORIGIN


def templates(estimate, *, shifted=False):
    points = _lattice()
    if shifted:
        moves = np.vstack((np.eye(3), -np.eye(3)))*.4
        masks = np.array([regions(points-d, estimate) == 0 for d in moves])
        return masks/masks.sum(1, keepdims=True)
    return np.eye(4)[regions(points, estimate)]


def estimated_operator(centers, grid):
    world = np.eye(4)
    world[:3, 3] = ORIGIN
    return footprint_operator(centers, grid[:3, :3], LATTICE, world)


def occupancy(centers, grid, estimate):
    offsets = (np.indices((4,)*3).reshape(3, -1).T+.5)/4.-.5
    points = centers[:, None, :]+offsets @ grid[:3, :3].T
    return (regions(points, estimate) == 0).mean(1)
