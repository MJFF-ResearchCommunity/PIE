"""Synthetic panels for the joint anatomical and regional signal experiments."""
from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse

from . import regional_phantom as ph
from .regional_joint import AnatomicalPrior, RegionalSignal, joint_signal
from .regional_relaxometry import fit_regional_water
from .regional_signal import (
    UnresolvedRegion, fixed_region_weights, fractional_weights, reconstruction_weights,
    tissue_weights,
)
from .tissue_reconstruction import TissueReconstruction, paired_signals

STATES = ("baseline", "target", "neighbor", "new_target", "new_neighbor")


def _adjusted(geometry, delta):
    return replace(geometry, center=geometry.center+delta[:3],
                   radii=geometry.radii*(1.+delta[3]))


def _prior(geometry, centers, grid):
    def sample(points, delta):
        return ph.regions(points, _adjusted(geometry, delta))
    return AnatomicalPrior(centers, grid[:3, :3], sample)


@dataclass(frozen=True)
class View:
    centers: np.ndarray
    grid: np.ndarray
    readings: np.ndarray


def _generate(scene, case, condition, position, *, view="base", thick=False):
    xyz, grid = ph.geometry(scene.phase, position, view=view, thick=thick)
    responses = ph.curves(scene, condition, 90.)
    # The second stack has independent errors. Competing second-view designs
    # use common random numbers. Extra visits use new errors of both kinds.
    readings = []
    for visit, ids in enumerate(([0, 1, 2], [1], [2])):
        keys = (case, 11, condition, position, int(thick), int(view != "base"), visit)
        mix = ph.render(scene, xyz, grid, condition, ph.stream(*keys, 0))
        readings.extend(ph.observe(responses[ids], mix, ph.SD[condition], ph.stream(*keys, 1)))
    return View(xyz, grid, np.stack(readings))


def _measure(result):
    fit, reason = fit_regional_water(result.signal[None, :], *ph.encoding(),
                                     [90.], noise_sd=result.noise_sd)
    record = dict(status=reason, delta=result.adjustments.tolist(),
                  limited=result.limits, noise=result.noise_sd)
    if fit is not None:
        record.update(f=fit.f90, sd=fit.sd90, boundary=fit.boundary)
    return record


def _linear(w, readings, sigma):
    return RegionalSignal(w @ readings, float(np.linalg.norm(w)*sigma), np.zeros((1, 4)), 0)


def _extract(fn):
    try:
        result = fn()
        return _measure(result), result.signal
    except (UnresolvedRegion, np.linalg.LinAlgError) as issue:
        return dict(status=str(issue)), None


def _single(view, geometry, sigma, family):
    prior = _prior(geometry, view.centers, view.grid)
    if family == "joint":
        h = ph.estimated_operator(view.centers, view.grid)
        old = h @ ph.templates(geometry)
        occ = ph.occupancy(view.centers, view.grid, geometry)
        rules = dict(fixed=lambda y: _linear(fixed_region_weights(view.centers, occ, view.grid), y, sigma),
                     previous=lambda y: _linear(tissue_weights(old), y, sigma),
                     matched=lambda y: _linear(tissue_weights(prior.base), y, sigma),
                     joint=lambda y: joint_signal(prior, y, noise_sd=sigma))
    else:
        rules = dict(robust=lambda y: joint_signal(prior, y, noise_sd=sigma, uncertain=True))
    return {name: [_extract(lambda: fn(y)) for y in view.readings] for name, fn in rules.items()}


def _paired(views, geometry, sigma):
    first, repeat, tilt = views
    operators = [ph.estimated_operator(v.centers, v.grid) for v in (first, tilt)]
    priors = [_prior(geometry, v.centers, v.grid) for v in (first, tilt)]

    def footprint(delta):
        return fractional_weights(ph.templates(_adjusted(geometry, delta))[:, 0])

    methods = dict(repeat=[], combined=[], pooled=[], ridge=[])
    for name, idx, second in (("repeat", 0, repeat), ("combined", 1, tilt)):
        op = sparse.vstack((operators[0], operators[idx]), format="csr")
        solve = TissueReconstruction(op)
        if idx:
            ridge = reconstruction_weights(op, footprint(np.zeros(4)))
        for a, b in zip(first.readings, second.readings, strict=True):
            if idx:
                methods["ridge"].append(_extract(lambda: _linear(ridge, np.vstack((a, b)), sigma)))
            try:
                simple, dual = paired_signals([priors[0], priors[idx]], (a, b), solve,
                                               footprint, noise_sd=sigma)
                methods[name].append((_measure(dual), dual.signal))
                if idx:
                    methods["pooled"].append((_measure(simple), simple.signal))
            except (UnresolvedRegion, np.linalg.LinAlgError) as issue:
                methods[name].append((dict(status=str(issue)), None))
                if idx:
                    methods["pooled"].append((dict(status=str(issue)), None))
    return methods


def trial(case, condition, position, family):
    if family not in ("joint", "robust", "rotation"):
        raise ValueError("Unknown regional comparison")
    scene = replace(ph.anatomy(case), center=ph.stream(case, 10).uniform(-1., 1., 3))
    estimate = ph.estimated_geometry(scene, case, condition)
    sigma = ph.SD[condition]
    if family == "rotation":
        views = [_generate(scene, case, condition, position, view=k, thick=True)
                 for k in ("base", "repeat", "tilt_x")]
        estimates = _paired(views, estimate, sigma)
    else:
        view = _generate(scene, case, condition, position)
        estimates = _single(view, estimate, sigma, family)
    # Only this evaluation layer receives truth. No reference-derived weights.
    target = ph.curves(scene, condition, 90.)[0, :2].mean(0)
    displacement = estimate.center-scene.center
    if not np.isclose(np.linalg.norm(displacement), (0., .5, 1.)[condition], atol=1.e-12, rtol=0.):
        raise ValueError("Anatomical displacement violates protocol")
    methods = {}
    for name, values in estimates.items():
        first, signal = values[0]
        if signal is not None:
            first["signal"] = float(100*np.sqrt(np.mean((signal-target)**2)))
            offset = np.mean(first["delta"], axis=0)[:3]
            first["center"] = float(np.linalg.norm(offset+displacement))
        methods[name] = [record for record, _ in values]
    return dict(case=case, condition=ph.CONDITIONS[condition], position=position,
                truth=scene.fraction, initial_offset=displacement.tolist(), methods=methods)
