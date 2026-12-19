"""Locked follow-up to the SRPBS scanner study. Aggregate outputs only.

Public PIE estimators are fitted independently for each held-out person.
See documentation/preregistration_volume_combat.md for the decision rules.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from external_travellers import FEATURES, K, STRUCT, cv, study
from pie.imaging.scanner_offsets import fit_scanner_offsets
from pie.imaging.volume_combat import fit_volume_combat, paired_log_shifts

MODES = ("paired_location", "offset", "location", "location_scale", "legacy")
EXPECTED = {"srpbs": (9, ["COI", "HKH", "HUH", "KUS", "KUT", "SWA"]),
            "thp": (5, ["CCF", "DART", "IOWA", "JHU", "MGH", "UCI", "UMN", "UW"])}
AT = [FEATURES.index(k) for k in K]
FAIL = (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError, ZeroDivisionError)


def read_table(path, digest, cohort):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Feature digest mismatch")
    d = pd.read_csv(io.BytesIO(raw), dtype={"sub": str, "scanner": str})
    n, sites = EXPECTED[cohort]
    cov = ["age", "sex", "eTIV"] if cohort == "srpbs" else ["eTIV"]
    if (len(d) != n * len(sites) or d["sub"].nunique() != n or
            d[["sub", "scanner"]].isna().any().any() or
            d["sub"].str.strip().eq("").any() or
            (cohort == "thp" and d[["age", "sex"]].notna().any().any()) or
            sorted(d.scanner.unique()) != sites or d.duplicated(["sub", "scanner"]).any() or
            not np.isfinite(d[FEATURES + cov]).all().all() or
            not (d[FEATURES + ["eTIV"]] > 0).all().all() or not d.qc_pass.eq(1).all()):
        raise ValueError("Incomplete or invalid input. No replacements or rescoring")
    return d.sort_values(["sub", "scanner"]).reset_index(drop=True), cov


def predict(train, test, mode, cov):
    if set(train["sub"]) & set(test["sub"]):
        raise ValueError("Participant leakage")
    if mode == "legacy":
        return study._fit_apply(train, test, FEATURES)[0][K].to_numpy(float)
    if mode == "offset":
        fit = fit_scanner_offsets(train, K)
    else:
        fit = fit_volume_combat(train, FEATURES, mode=mode,
                                covariates=() if mode == "paired_location" else cov)
    return fit.apply(test)[K].to_numpy(float)


def cubes(groups, weights, cov, modes):
    if np.count_nonzero(weights) < 3:
        return {}
    outputs = {m: [] for m in modes}
    raw = []
    for i in np.flatnonzero(weights):
        test = groups[i]
        blocks = [g for j, g in enumerate(groups) if j != i for _ in range(int(weights[j]))]
        train = pd.concat(blocks, ignore_index=True)
        if set(train["sub"]) & set(test["sub"]):
            raise RuntimeError("Bootstrap overlap")
        # Only AFTER withholding all copies of i, give duplicate training
        # panels individual labels for fitting the person-level design.
        train["sub"] = np.repeat(["copy" + str(j) for j in range(len(blocks))], len(test))
        test = test.assign(sub="heldout")
        raw.extend([test[K].to_numpy(float)] * int(weights[i]))
        for mode in list(outputs):
            try:
                with np.errstate(divide="raise", invalid="raise", over="raise"):
                    y = predict(train, test, mode, cov)
                if not (np.isfinite(y) & (y > 0)).all():
                    raise ValueError("Invalid prediction")
            except FAIL:
                del outputs[mode]
            else:
                outputs[mode].extend([y] * int(weights[i]))
    return {"raw": np.stack(raw), **{m: np.stack(v) for m, v in outputs.items()}}


def statistics(cube):
    if not cube:
        return {}
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        baseline = cv(cube["raw"])
        spread = cube["raw"].mean(1).std(0, ddof=1)
        if (baseline <= 0).any() or (spread <= 0).any():
            return {}
        out = {}
        for method, x in cube.items():
            try:
                v = cv(x)
                retention = x.mean(1).std(0, ddof=1) / spread
                if (v <= 0).any() or not np.isfinite(np.r_[retention, v]).all():
                    continue
                out[method] = dict(cv_pct=dict(zip(STRUCT, v.tolist())),
                                   median_vs_raw=float(np.median(v / baseline)),
                                   retained=int(((retention >= .90) & (retention <= 1.10)).sum()),
                                   retention=dict(zip(K, retention.tolist())))
            except FloatingPointError:
                continue
        return out


def ratio(stats, a, b):
    va, vb = [np.array([stats[m]["cv_pct"][s] for s in STRUCT]) for m in (a, b)]
    return float(np.median(va / vb))


def _init(path, digest, cohort):
    global GROUPS, COV
    df, COV = read_table(path, digest, cohort)
    GROUPS = [g for _, g in df.groupby("sub", sort=True)]


def _draw(w):
    if np.count_nonzero(w) < 3:
        return {}
    stats = statistics(cubes(GROUPS, w, COV, MODES[:-1]))
    out = {m: s["median_vs_raw"] for m, s in stats.items() if m != "raw"}
    for a, b in [("paired_location", "offset"), ("offset", "location_scale")]:
        if a in out and b in out:
            out[a + "_vs_" + b] = ratio(stats, a, b)
    return out


def bootstrap(path, digest, jobs):
    draws = np.random.default_rng(20261218).multinomial(9, np.ones(9)/9, size=10000)
    unique, freq = np.unique(draws, axis=0, return_counts=True)
    keys = [*MODES[:-1], "paired_location_vs_offset", "offset_vs_location_scale"]
    values = {k: [] for k in keys}
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init,
                             initargs=(path, digest, "srpbs")) as pool:
        for n, v in zip(freq, pool.map(_draw, unique, chunksize=10)):
            for k, value in v.items():
                values[k].extend([value] * int(n))
    return {k: dict(estimable=len(v), ci95=np.percentile(v, [2.5, 97.5]).tolist()
                    if len(v) >= 9500 else None) for k, v in values.items()}


def _paired_predictions(x):
    return np.stack([x[i] * np.exp(-paired_log_shifts(np.delete(x, i, axis=0)))
                     for i in range(len(x))])


def paired_ratio(x):
    y = _paired_predictions(x)
    return float(np.median(cv(y[:, :, AT]) / cv(x[:, :, AT])))


def thp_screen(x):
    obs = paired_ratio(x)
    deletion = [paired_ratio(np.delete(x, i, axis=0)) for i in range(len(x))]
    rng = np.random.default_rng(20261219)
    extreme = 0
    for _ in range(9999):
        perm = np.stack([t[rng.permutation(len(t))] for t in x])
        extreme += int(paired_ratio(perm) <= obs + 1e-12)
    return dict(p_permutation=(1 + extreme)/10000, delete_one_range=[min(deletion), max(deletion)])


def evaluate(cohort, path, digest, jobs):
    _init(path, digest, cohort)
    x = np.stack([g[FEATURES].to_numpy(float) for g in GROUPS])
    cube = cubes(GROUPS, np.ones(len(GROUPS), int), COV, MODES)
    point = statistics(cube)
    result = dict(cohort=cohort, table_sha256=digest, people=len(GROUPS),
                  scanners=EXPECTED[cohort][1], point=point,
                  failed_point_modes=sorted(set(MODES) - set(point)))
    if "paired_location" not in point:
        return dict(result, passes=False)
    np.testing.assert_allclose(cube["paired_location"], _paired_predictions(x)[:, :, AT], rtol=1e-11)
    primary = point["paired_location"]
    ok = primary["median_vs_raw"] < 1 and primary["retained"] == 15
    for a, b in [("paired_location", "offset"), ("offset", "location_scale")]:
        if a in point and b in point:
            result[a + "_vs_" + b] = ratio(point, a, b)
    if cohort == "srpbs":
        result["bootstrap"] = bootstrap(path, digest, jobs)
        ci = result["bootstrap"]["paired_location"]["ci95"]
        ok = ok and ci is not None and ci[1] < 1
    else:
        result.update(thp_screen(x))
        ok = ok and result["p_permutation"] <= .05 and result["delete_one_range"][1] < 1
    return dict(result, passes=bool(ok))


def simulate():
    """Untuned known-truth check, plus a zero-effect negative control."""
    rng = np.random.default_rng(20261220)
    report = {}
    for scenario in ["shared", "null", "heteroscedastic"]:
        ratios = {"paired_location": [], "offset": []}
        for _ in range(500):
            truth = 8 + rng.normal(0, .25, (9, 1, 91))
            shift = rng.normal(0, .055, (1, 6, 91))
            shift -= shift.mean(1, keepdims=True)
            noise = rng.normal(0, .035, (9, 6, 91))
            if scenario == "heteroscedastic":
                noise *= np.linspace(.5, 2, 6)[None, :, None]
            z = truth + noise + (0 if scenario == "null" else shift)
            y = np.log(_paired_predictions(np.exp(z)))
            within = z - z.mean(1, keepdims=True)
            b = z - (within.sum(0, keepdims=True) - within) / 8
            for m, a in [("paired_location", y), ("offset", b)]:
                ratios[m].append(float(np.sqrt(np.mean((a - truth)**2)/np.mean((z - truth)**2))))
        report[scenario] = {m: np.percentile(v, [2.5, 50, 97.5]).tolist() for m, v in ratios.items()}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["thp", "srpbs", "simulate"])
    p.add_argument("--table", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    result = simulate() if a.study == "simulate" else evaluate(a.study, a.table, a.sha256, a.jobs)
    print(json.dumps(result, indent=2, allow_nan=False))
