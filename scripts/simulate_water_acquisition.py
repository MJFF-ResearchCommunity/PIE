"""Known signal, drift, noise and timing controls for the acquisition model."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.freewater_scanners import relaxation_fraction
from pie.imaging.robust_water import fit_acquisition_water, fit_robust_water
from pie.imaging.water_acquisition import TIMES
from pie.imaging.water_signal import calibrate_baselines, retime_fraction
from prepare_paired_dwi import signature

SEED = 20261221


def schedule(root, study, offset, lock):
    path = root / f"inputs-{study}.json"
    if signature(path) != lock:
        raise ValueError("Changed input manifest")
    hashes = json.loads(path.read_bytes())
    for i in range(offset, len(hashes), 4 if study == "antwerp" else 2):
        target = root / study / f"{i}.npz"
        if signature(target) != hashes[i]:
            raise ValueError("Signal fingerprint mismatch")
        with np.load(target, allow_pickle=False) as data:
            if data["placed"]:
                return data["b"], data["v"], float(data["te"]), float(data["tr"])
    raise ValueError("No eligible gradient schedule")


def simulate(rng, b, v, snr, drift):
    t = np.arange(len(b))
    gain = (1 + drift) ** ((t - t[b == 0].mean()) / (len(b) - 1))
    sigma = 1000 / snr if snr else 0.

    def observe(x):
        if not snr:
            return x
        noise = rng.normal(scale=sigma, size=(2, *x.shape))
        return np.hypot(x + noise[0], noise[1])

    refs = observe(rng.uniform(800., 1200., (4096, 1)) * gain[b == 0])
    cal = calibrate_baselines(refs, b)
    v = v.copy()
    v[:, b > 0] /= np.linalg.norm(v[:, b > 0], axis=0)
    n = 32 if snr else 1
    signals, truth = [], []
    for tensor in ((.6, .8, 1.2), (.4, .5, 1.5)):
        tissue = np.exp(-b / 1000 * (tensor @ (v**2)))
        for f in (.1, .3, .5):
            a = 1000 * gain * ((1-f) * tissue + f * np.exp(-.003*b))
            signals.extend(observe(np.tile(a, (n, 1))))
            truth.extend([f] * n)
    y = np.array(signals)
    control = fit_robust_water(y, b, v, loss="linear")
    model = fit_acquisition_water(y, b, v, gain=cal.gain, sigma=cal.sigma)
    errors = np.column_stack([control["f"], model["f"]]) - np.array(truth)[:, None]
    recovery = dict(sigma=cal.sigma, expected_sigma=sigma, expected_drift=drift,
                    drift=float(cal.gain[-1] / cal.gain[0] - 1))
    return errors, recovery


def summary(errors, snr):
    common = np.isfinite(errors).all(axis=1)
    selected = errors[common]
    result = dict(n=len(errors), common=int(common.sum()), passed=False)
    for j, name in enumerate(("linear", "combined")):
        vals = selected[:, j]
        result[name] = dict(valid=int(np.isfinite(errors[:, j]).sum()),
                            bias=float(vals.mean()) if len(vals) else None,
                            mae=float(np.abs(vals).mean()) if len(vals) else None,
                            maximum=float(np.abs(vals).max()) if len(vals) else None)
    if snr == 0:
        result["passed"] = bool(np.isfinite(errors[:, 1]).all() and np.abs(errors[:, 1]).max() <= .001)
    elif common.mean() >= .9:
        diff = result["combined"]["mae"] - result["linear"]["mae"]
        result.update(change=diff, passed=diff <= .005 and (snr != 15 or diff < 0))
    return result


def timing_test(te, tr):
    errors = []
    for t in TIMES:
        for base in (0., .1, .3, .5, 1.):
            f = relaxation_fraction(te, tr, fraction=base, t2=(t, 1.5))
            target = relaxation_fraction(.08, 5., fraction=base, t2=(t, 1.5))
            actual = retime_fraction(f, te, tr, t2=(t, 1.5))
            errors.extend([abs(target - actual),
                           abs(f - retime_fraction(actual, .08, 5., target=(te, tr), t2=(t, 1.5)))])
    return max(errors)


def run(root, locks):
    rng = np.random.default_rng(SEED)
    methods = [("antwerp", 0), ("original", 0), ("original", 1), ("transfer", 0), ("transfer", 1)]
    records = {0: [], 40: [], 15: []}
    by_protocol, timing = {}, []
    for study, offset in methods:
        b, v, te, tr = schedule(root, study, offset, locks[study])
        timing.append(timing_test(te, tr))
        key = f"{study}-{offset}"
        by_protocol[key] = []
        for snr, blocks in records.items():
            for drift in (0., -.06):
                errors, recovered = simulate(rng, b, v, snr, drift)
                blocks.append(errors)
                by_protocol[key].append(dict(snr=snr, **recovered, results=summary(errors, snr)))
        print("Completed", key, flush=True)
    pooled = {str(k): summary(np.vstack(blocks), k) for k, blocks in records.items()}
    by_drift = {str(k): [summary(np.vstack(blocks[j::2]), k) for j in range(2)]
                for k, blocks in records.items()}
    ok = all(item["passed"] for item in pooled.values()) and max(timing) < 1.e-12
    seal(root / "controls.json", dict(protocols=by_protocol, pooled=pooled, by_drift=by_drift,
                                      timing_max_error=max(timing), passed=ok))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for name in ("antwerp", "original", "transfer"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    run(args.root, vars(args))
