"""Known-signal checks for calibrated free-water tensor estimation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from collect_icv_repeats import seal
from pie.imaging.robust_water import fit_acquisition_water
from pie.imaging.water_tensor import fit_log_tensor_water

SEED = 20261221
SHAPES = {"isotropic": [.8, .8, .8], "moderate": [1.3, .6, .5], "strong": [1.7, .5, .2]}
ARMS = ("control", "log", "stabilized", "weaker")


def sampling(n, low, high, seed=SEED):
    b = np.repeat([0., 500., 1500.], [n, low, high])
    g = np.random.default_rng(seed).normal(size=(3, len(b)))
    g /= np.linalg.norm(g, axis=0)
    g[:, b == 0] = 0.
    return b, g


def fa(eigen):
    return np.sqrt(1.5) * np.linalg.norm(eigen-eigen.mean(-1, keepdims=True), axis=-1) / np.linalg.norm(eigen, axis=-1)


def evaluate(fit, fraction, eigen, *, noiseless):
    use = fit["physical"]
    delta = 100 * (fit["f"][use] - fraction)
    out = dict(counts=fit["counts"], valid=int(use.sum()), total=len(use), passed=False,
               bias_pp=None, absolute_pp=None, fa_bias=None)
    if not len(delta):
        return out
    xx, yy, zz, xy, xz, yz = fit["tissue_elements"][use].T
    mats = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]).transpose(2, 0, 1)
    df = fa(np.linalg.eigvalsh(mats)) - fa(eigen)
    out.update(bias_pp=float(np.median(delta)), absolute_pp=float(np.median(abs(delta))),
               fa_bias=float(np.median(df)))
    out["passed"] = bool(abs(delta).max() <= .001 if noiseless else (
        use.mean() >= .9 and abs(out["bias_pp"]) <= 3. and out["absolute_pp"] <= 10.))
    return out


def cell(item):
    index, (protocol, shape, fraction, snr), seed, draws = item
    b, g = sampling(*(6, 32, 32) if protocol == "balanced" else (7, 15, 60), seed=seed)
    rot = Rotation.from_rotvec([.3, -.7, .4]).as_matrix()
    eigen = np.array(SHAPES[shape]) / 1000.
    d = (rot * eigen) @ rot.T
    data = ((1. - fraction) * np.exp(-b * np.sum(g * (d @ g), axis=0))
            + fraction * np.exp(-.003 * b))
    sigma = 1. / snr if snr else 0.
    y = data[None, :]
    if snr:
        rng = np.random.default_rng([seed, index])
        noise = rng.normal(0., sigma, size=(2, draws, len(b)))
        y = np.hypot(data + noise[0], noise[1])
    opts = dict(gain=np.ones(len(b)), sigma=sigma)
    fits = {"control": fit_acquisition_water(y, b, g, **opts)}
    for method, multiplier in zip(ARMS[1:], (0., 2., .5)):
        fits[method] = fit_log_tensor_water(y, b, g, shape_strength=multiplier, **opts)
    return dict(protocol=protocol, shape=shape, fraction=fraction, snr=snr,
                arms={k: evaluate(fit, fraction, eigen, noiseless=not snr) for k, fit in fits.items()})


def run(root, jobs, *, fresh=False):
    seed, draws = (SEED+1, 256) if fresh else (SEED, 64)
    grid = product(("balanced", "asymmetric"), SHAPES, (.10, .35, .70), (None, 20, 40))
    with ProcessPoolExecutor(jobs) as pool:
        cells = list(pool.map(cell, ((i, a, seed, draws) for i, a in enumerate(grid))))
    passed = {m: all(c["arms"][m]["passed"] for c in cells) for m in ARMS}
    if not fresh:
        original = [dict(row, arms={k: v for k, v in row["arms"].items() if k != "weaker"})
                    for row in cells]
        seal(root / "tensor_controls.json", dict(cells=original,
             passed={k: v for k, v in passed.items() if k != "weaker"}))
    name = "fresh" if fresh else "sensitivity"
    seal(root / f"{name}_controls.json", dict(seed=seed, draws=draws, cells=cells, passed=passed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    run(args.root, args.jobs, fresh=args.fresh)
