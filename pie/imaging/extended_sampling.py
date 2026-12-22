"""Extend measured diffusion support with an exact central-block check."""
from dataclasses import replace

import numpy as np

from .coordinate_observations import LocalSeries
from .diffusion_repeats import signal_reader
from .posterior_map import posterior_map


def extend_series(block, sample, side, image, frames, *, padding=2):
    """Read extra measured native voxels around an existing anatomical box.

    Preserve the lattice center, frozen signal values and original tissue
    probabilities. Extrapolation and implicit changes of frame order are errors.
    """
    take = np.asarray(frames)
    if (type(padding) is not int or not 1 <= padding <= 4 or image.ndim != 4
            or take.dtype.kind != "b" or take.shape != (image.shape[3],)
            or take.sum() != block.data.shape[1] or not np.array_equal(sample["shape"], image.shape[:3])
            or not np.allclose(image.affine, sample["grid"], rtol=0., atol=1.e-5)):
        raise ValueError("Invalid extended sampling grid, frames or padding")
    origin = sample[f"indices{side}"][0]-padding
    shape = tuple(n+2*padding for n in block.shape)
    idx = origin+np.indices(shape).reshape(3, -1).T
    if (idx < 0).any() or (idx >= np.array(image.shape[:3])).any():
        raise ValueError("Expanded field exceeds measured bounds")
    center = np.zeros(shape, bool)
    center[padding:-padding, padding:-padding, padding:-padding] = True
    core = center.ravel()
    if not np.array_equal(idx[core], sample[f"indices{side}"]):
        raise ValueError("Central coordinates changed")
    y = signal_reader(image)(tuple(idx.T))[:, take]
    if not np.array_equal(y[core], block.data):
        raise ValueError("Central diffusion values changed")
    region = posterior_map(sample["patch"], sample["source_grid"], side, sample["to_source"])
    prior, _, _ = region.design(idx, sample["grid"])
    if not np.array_equal(prior.base[core, 2], block.outside):
        raise ValueError("Central occupancies changed")
    grid = block.grid.copy()
    grid[:3, 3] -= grid[:3, :3] @ np.full(3, padding)
    result = LocalSeries(shape, grid, y, prior.base[:, 2])
    if not np.allclose(result.center, block.center, atol=1.e-9, rtol=0.):
        raise ValueError("Sampling center changed")
    return result


def extend_acquisition(scan, sample, image, retain, *, padding=2):
    blocks = tuple(extend_series(block, sample, side, image, retain, padding=padding)
                   for side, block in enumerate(scan.blocks))
    return replace(scan, blocks=blocks)
