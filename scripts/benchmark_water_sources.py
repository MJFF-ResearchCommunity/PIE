"""Independent synthetic comparison of PIE and DIPY on identical measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from collect_icv_repeats import seal
from pie.imaging.water_support import fit_common, METHODS
from simulate_water_tensor import SHAPES, sampling

SEED = 20261223


def recovery(fit, fraction, exact):
    delta = 100. * (fit["f"][fit["valid"]] - fraction)
    row = dict(n=len(fit["f"]), returned=int(fit["returned"].sum()), checked=int(fit["status_ok"].sum()),
               eligible=len(delta), bias=None, error=None, passed=False)
    if len(delta):
        bias = float(np.median(delta))
        error = float(np.median(abs(delta)))
        passed = (abs(delta).max() <= .001 if exact else
                  len(delta) >= .9 * row["n"] and abs(bias) <= 3 and error <= 10)
        row.update(bias=bias, error=error, passed=bool(passed))
    return row


def score(item):
    i, (balanced, shape, fraction, snr) = item
    b, v = sampling(*((6, 32, 32) if balanced else (7, 15, 60)), seed=SEED)
    rot = Rotation.from_rotvec([.3, -.7, .4]).as_matrix()
    d = rot @ np.diag(np.array(SHAPES[shape]) / 1000.) @ rot.T
    signal = (1.-fraction) * np.exp(-b * np.einsum("ij,ij->j", v, d @ v)) + fraction * np.exp(-.003*b)
    sigma = 1./snr if snr else 0.
    y = signal[None, :]
    if snr:
        noise = np.random.default_rng([SEED, i]).normal(0., sigma, size=(2, 64, len(b)))
        y = np.hypot(signal + noise[0], noise[1])
    fits = fit_common(y, b, v, gain=np.ones(len(b)), sigma=sigma)
    return dict(balanced=balanced, tissue=shape, fraction=fraction, snr=snr,
                results={k: recovery(fits[k], fraction, snr is None) for k in METHODS})


def run(root, jobs):
    grid = product((True, False), SHAPES, (.10, .35, .70), (None, 20, 40))
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(score, enumerate(grid)))
    seal(root / "benchmark.json", dict(seed=SEED, cells=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    run(args.root, args.jobs)
