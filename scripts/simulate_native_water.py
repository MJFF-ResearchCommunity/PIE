"""Matched acquired-angle controls for sparse-reference free-water estimation."""
import argparse
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.robust_water import fit_single_reference_water
from pie.imaging.water_noise import patch_noise
from prepare_native_water import acquisition, visits


def controls(b, v, *, seed=20261221, draws=100):
    """Independent noise patches and matched test draws across acquisition designs."""
    rng = np.random.default_rng(seed)
    records = []
    for tensor in ((.8, .8, .8), (1.4, .6, .4)):
        for fraction in (.1, .3, .5):
            for snr in (15, 40):
                patch = rng.standard_normal((2, draws, 125, len(b))) / snr
                error = rng.standard_normal((2, draws, len(b))) / snr
                for weights in ((500, 1500), (700, 1200)):
                    bb = np.select((b == 500, b == 1500), weights, default=0)
                    adc = np.asarray(tensor) @ (v * v) / 1000
                    clean = (1 - fraction) * np.exp(-bb * adc) + fraction * np.exp(-.003 * bb)
                    truth = fit_single_reference_water(clean[None], bb, v, sigma=0)
                    if not truth["physical"][0] or abs(truth["f"][0] - fraction) > .0001:
                        raise ValueError("Failed noiseless recovery")
                    curve = np.linspace(.9, 1.1, 125)[:, None] * clean
                    scales = [patch_noise(x)[0] for x in np.hypot(curve + patch[0], patch[1])]
                    sigma = float(np.median(scales))
                    noisy = np.hypot(clean + error[0], error[1])
                    row = dict(tensor=tensor, fraction=fraction, snr=snr, shells=weights,
                               estimated_to_true=sigma * snr, noiseless=float(truth["f"][0]),
                               draws=draws)
                    diffs = []
                    for key, sd in (("zero", 0.), ("noise", sigma)):
                        fit = fit_single_reference_water(noisy, bb, v, sigma=sd)
                        diff = 100 * (fit["f"] - fraction)
                        ok = fit["physical"]
                        row[key] = dict(physical=int(ok.sum()), counts=fit["counts"],
                                        sum_abs_pp=float(np.abs(diff[ok]).sum()),
                                        sum_signed_pp=float(diff[ok].sum()))
                        diffs.append(diff)
                    change = np.abs(diffs[1]) - np.abs(diffs[0])
                    row.update(common=int(np.isfinite(change).sum()), sum_change_pp=float(np.nansum(change)))
                    records.append(row)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    _, _, b, v, _, _ = acquisition(visits(args.root)[0])
    seal(args.root / "controls.json", controls(b, v))
