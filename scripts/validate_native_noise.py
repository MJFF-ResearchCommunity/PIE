"""Independent spatial discrimination checks for candidate native denoising."""
import argparse
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.robust_water import fit_single_reference_water
from pie.imaging.water_noise import overlapping_estimates
from prepare_native_water import acquisition, visits


def spatial_controls(b, v, *, seed=20261222, repeats=100):
    rng = np.random.default_rng(seed)
    center = np.zeros((9, 9, 9), bool)
    center[4, 4, 4] = True
    tissue = np.exp(-b * (np.array([1.4, .6, .4]) @ (v*v)) / 1000.)
    water = np.exp(-b * .003)
    rows = []
    for snr in (15, 40):
        for width in (9, 3, 1):
            f = np.full(center.shape + (1,), .1)
            section = slice(4 - width//2, 5 + width//2)
            f[section, section, section] = .3
            true = tissue * (1 - f) + water * f
            inputs = {"raw": [], "denoised": []}
            scales = []
            # Reuse draws for each spatial arrangement at the same SNR.
            state = rng.bit_generator.state
            for _ in range(repeats):
                e = rng.standard_normal((2, *true.shape)) / snr
                x = np.hypot(true + e[0], e[1])
                y, s = overlapping_estimates(x, center, native=True)
                inputs["raw"].append(x[4, 4, 4])
                inputs["denoised"].append(y[0])
                scales.append(float(s[0]) * snr)
            if width != 1:
                rng.bit_generator.state = state
            row = dict(snr=snr, width=width, planned=repeats, relative_sd=float(np.median(scales)))
            errors = {}
            for method, data in inputs.items():
                signals = np.stack(data)
                fit = fit_single_reference_water(signals, b, v, sigma=1. / snr)
                err = 100. * (fit["f"] - .3)
                errors[method] = np.abs(err)
                valid = fit["physical"]
                row[method] = dict(physical=int(valid.sum()), signal_rmse=float(
                    np.sqrt(np.mean((signals - true[4, 4, 4])**2))),
                    bias=float(np.mean(err[valid])) if valid.any() else None,
                    mae=float(np.mean(np.abs(err[valid]))) if valid.any() else None)
            change = errors["denoised"] - errors["raw"]
            row.update(common=int(np.isfinite(change).sum()),
                       mean_change=float(np.nanmean(change)) if np.isfinite(change).any() else None)
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    _, _, b, v, _, _ = acquisition(visits(args.root)[0])
    seal(args.root / "spatial.json", spatial_controls(b, v))
