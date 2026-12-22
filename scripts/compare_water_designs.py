"""Exploratory shell-spacing diagnostics, separate from scanner validation decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.robust_water import fit_acquisition_water, fit_robust_water
from pie.imaging.water_design_qc import fraction_sensitivity
from pie.imaging.water_signal import calibrate_baselines
from prepare_paired_dwi import signature
from simulate_water_acquisition import schedule


def diagnostic(root, lock):
    b, v, _, _ = schedule(root, "antwerp", 0, lock)
    v[:, b > 0] /= np.linalg.norm(v[:, b > 0], axis=0)
    rng = np.random.default_rng(20261222)
    noise = rng.normal(scale=1/15, size=(2, 6*128, int((b <= 2050).sum())))
    results, errors = {}, {}
    for name, low, upper in (("actual", 700, 1200), ("wide", 500, 1500),
                             ("higher", 1000, 2000), ("extended", 700, 1200)):
        keep = (b <= 2050) | (name == "extended")
        weights = np.select([b == 700, b == 1200], [low, upper], default=b)[keep]
        directions = v[:, keep]
        info, truth, signals = [], [], []
        for eigen in ((.6, .8, 1.2), (.4, .5, 1.5)):
            tissue = np.diag(eigen) * .001
            attenuation = np.exp(-weights * (eigen @ (directions**2)) / 1000)
            for f in (.10, .30, .50):
                info.append(fraction_sensitivity(weights, directions, tissue, f, relative_sd=1/15))
                truth.extend([f] * 128)
                signals.extend([(1-f)*attenuation + f*np.exp(-weights*.003)] * 128)
        result = dict(observations=len(weights), sensitivity=info,
                      median_ratio=float(np.median([d["independent_norm_ratio"] for d in info])),
                      median_sd=float(np.median([d["local_sd"] for d in info])))
        results[name] = result
        if name == "extended":
            continue
        observed = np.hypot(np.asarray(signals) + noise[0], noise[1])
        fit = fit_acquisition_water(observed, weights, directions, gain=np.ones(len(weights)), sigma=1/15)
        errors[name] = fit["f"] - np.asarray(truth)
        values = fit["f"][fit["physical"]]
        result.update(physical=len(values), planned=len(truth),
                      at_limit=int(((values <= .001) | (values >= .999)).sum()))
    common = np.isfinite(np.stack(list(errors.values()))).all(axis=0)
    if not common.any():
        raise ValueError("No common fits for design comparison")
    for name, err in errors.items():
        x = err[common]
        results[name].update(common=len(x), mae=float(np.abs(x).mean()), bias=float(x.mean()),
                             p95=float(np.percentile(np.abs(x), 95)))
    return results


def limits(item):
    path, digest, ref = item
    if signature(path) != digest or ref["digest"] != digest:
        raise ValueError("Changed signal records")
    with np.load(path, allow_pickle=False) as a:
        if not a["placed"]:
            return {}
        y, b, v = a["y"], a["b"], a["v"]
        cal = calibrate_baselines(a["references"], b)
    fits = dict(linear=fit_robust_water(y, b, v, loss="linear"),
                combined=fit_acquisition_water(y, b, v, gain=cal.gain, sigma=cal.sigma))
    out = {}
    for method, fit in fits.items():
        vals = fit["f"][fit["physical"]]
        low, high = int((vals <= .001).sum()), int((vals >= .999).sum())
        if (low + high != ref["fits"][method]["at_limit"]
                or fit["counts"] != ref["fits"][method]["counts"]):
            raise ValueError("Did not reproduce fit status")
        out[method] = [len(vals), low, high]
    return out


def run(root, lock, visits, jobs):
    models = diagnostic(root, lock)
    path = root / "visits-antwerp.json"
    if signature(path) != visits:
        raise ValueError("Unexpected paired study")
    digests = json.loads((root / "inputs-antwerp.json").read_bytes())
    expected = json.loads(path.read_bytes())
    tasks = [(root / "antwerp" / f"{i}.npz", digest, ref)
             for i, (digest, ref) in enumerate(zip(digests, expected, strict=True))]
    with ProcessPoolExecutor(jobs) as pool:
        scans = list(pool.map(limits, tasks))
    totals = {m: np.sum([v[m] for v in scans if m in v], axis=0).tolist()
              for m in ("linear", "combined")}
    seal(root / "exploratory.json", dict(designs=models, physical_low_high=totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--lock", required=True)
    parser.add_argument("--visits", required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.lock, args.visits, args.jobs)
