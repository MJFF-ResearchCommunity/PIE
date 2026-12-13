"""Permutation baseline for gate 1 of the PPMI harmonisation test
(documentation/preregistration_harmonisation_permutation.md).

Gate 1 scored batch classifiers out of fold after ComBat was fitted inside each training fold, and read 0.50 as
chance. This script measures what that exact procedure gives when the batch label carries no usable information,
with two worlds built from the same controls:

    model   the reference. The controls are harmonised once on the full sample, the labels are permuted, and each
            batch's fitted ComBat location and scale effect is put back according to the permuted label: batch
            effects of realistic size exist and are exactly of the form ComBat removes, and nothing else follows
            the label;
    labels  reported, not the reference. The labels are permuted and the volumes left as they are, so the real
            scanner effects stay in the data as structure unrelated to the label, a situation the fold-wise
            ComBat fit handles differently from real batches (see the pre-registration).

For every permutation the statistic is gate 1's own: the mean over the same 10 repeats (seeds 20261015 + r) of
``batch_auroc`` from the frozen ``scripts/analyse_harmonisation_ppmi.py``, which is imported and not changed.

    PYTHONPATH=. python scripts/analyse_harmonisation_permutation.py --derived D --ppmi P \
        --reference <harmonisation_result.json of the 13 Dec run> --out <dir> [--workers 12]
    PYTHONPATH=. python scripts/analyse_harmonisation_permutation.py --synthetic --n-perm 20 --out <dir>   # every value fake
    PYTHONPATH=. python scripts/analyse_harmonisation_permutation.py --calibrate 10 --n-perm 8 --out <dir> # synthetic sets
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                 # one thread per process: the permutations run in parallel processes

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pie.imaging.harmonize import combat, combat_apply  # noqa: E402

_spec = importlib.util.spec_from_file_location("analyse_harmonisation_ppmi", Path(__file__).with_name("analyse_harmonisation_ppmi.py"))
hp = importlib.util.module_from_spec(_spec)        # the frozen test: loader, features, batch_auroc, seeds
_spec.loader.exec_module(hp)

PERM_SEED = 20261213                               # permutation i uses seed PERM_SEED + i
N_PERM = 1000
ALLOWANCE = 0.10                                   # gate 1 allowed 0.10 above chance (0.60 against 0.50)
ALPHA = 0.05                                       # one-sided, per classifier; with DETECT_FLOOR: "residual signal detected"
DETECT_FLOOR = {"logistic": 0.0255, "forest": 0.0506}   # largest excess in 10 synthetic sets with no such signal (pre-registration)
REFERENCE_WORLD = "model"
NULLS = ("labels", "model")
CLASSIFIERS = ("logistic", "forest")
CONFIGS = [(n, m, c) for n in NULLS for m in ("harmonised", "raw") for c in CLASSIFIERS]
ROUND_TRIP_TOL, REFERENCE_TOL = 1e-9, 1e-6
_G = {}                                            # data of the process running permutations (set by _init)


def key(null, mode, clf):
    return f"{null}_{mode}_{clf}"


def controls(d):
    """The analysed controls, selected and ordered exactly as the frozen ``analyse`` does."""
    hc_all = d[d["dx"].eq("HC")]
    n = hc_all["batch"].value_counts()
    keep = n[n >= hp.MIN_HC].index
    return hc_all[hc_all["batch"].isin(keep)].reset_index(drop=True)


def inverse_model(model):
    """A model whose application undoes ``model``: applied to harmonised rows it puts back the location and scale
    effect of whatever batch each row is labelled with. ComBat maps z to (z - gamma) / sqrt(delta); the inverse is
    the same map with gamma' = -gamma / sqrt(delta) and delta' = 1 / delta."""
    inv = dict(model)
    inv["gamma"] = -model["gamma"] / np.sqrt(model["delta"])
    inv["delta"] = 1.0 / model["delta"]
    return inv


def prepare(hc):
    """Full-sample ComBat on the controls (the frozen call): harmonised rows, the inverse model, and the largest
    relative error of putting the batch effects back with the true labels (must reproduce the volumes)."""
    harm, model = combat(hc, hp.FEATURES, "batch", hp.COVARS)
    inv = inverse_model(model)
    y = hc[hp.FEATURES].to_numpy(float)
    back = combat_apply(inv, harm)[hp.FEATURES].to_numpy(float)
    return harm, inv, float(np.max(np.abs(back - y) / np.maximum(np.abs(y), 1.0)))


def permuted(labels, i):
    """Permutation ``i`` of the batch labels (batch sizes kept); a negative ``i`` is the identity."""
    labels = np.asarray(labels)
    return labels if i < 0 else np.random.default_rng(PERM_SEED + i).permutation(labels)


def statistic(data, mode, clf, repeats):
    """Gate 1's statistic: the mean of ``repeats`` runs of the frozen out-of-fold batch AUROC."""
    return float(np.mean([hp.batch_auroc(data, mode, hp.SEED + r, clf) for r in range(repeats)]))


def one_permutation(i, hc, harm, inv, configs=CONFIGS, repeats=hp.REPEATS):
    """Every configured statistic for permutation ``i``: under ``labels`` the volumes stay with the participant;
    under ``model`` the fitted batch effects follow the permuted label."""
    t0 = time.monotonic()
    lab = permuted(hc["batch"].to_numpy(), i)
    data = {"labels": hc.assign(batch=lab)}
    if any(n == "model" for n, _, _ in configs):
        data["model"] = combat_apply(inv, harm.assign(batch=lab))
    row = {"perm": i, **{key(n, m, c): statistic(data[n], m, c, repeats) for n, m, c in configs}}
    row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def _init(hc, configs, repeats):
    """Start of a process that runs permutations: the full-sample fit is recomputed there (deterministic)."""
    harm, inv, _ = prepare(hc)
    _G.update(hc=hc, harm=harm, inv=inv, configs=configs, repeats=repeats)


def _task(i):
    return one_permutation(i, _G["hc"], _G["harm"], _G["inv"], _G["configs"], _G["repeats"])


def _read(table):
    """The permutation table with every value exactly as written."""
    return pd.read_csv(table, float_precision="round_trip").astype({"perm": int})


def run_permutations(hc, harm, inv, n_perm, table, configs=CONFIGS, repeats=hp.REPEATS, workers=1):
    """Permutations 0..n_perm-1, one row each in ``table`` (appended as they finish). Rows already there are kept:
    a permutation is fixed by its index, so a restart cannot change a value."""
    cols = ["perm", *[key(*c) for c in configs], "seconds"]
    table = Path(table)
    if table.exists():
        lines = table.read_text().splitlines()
        if lines[0].split(",") != cols:
            raise SystemExit(f"{table} was written with other settings: {lines[0]}")
        whole = [ln for ln in lines if ln.count(",") == len(cols) - 1 and ln.split(",")[-1] != ""]
        if len(whole) != len(lines) or not table.read_text().endswith("\n"):
            table.write_text("\n".join(whole) + "\n")   # a row cut short by an interruption is dropped as text: it runs again
    else:
        table.write_text(",".join(cols) + "\n")
    done = _read(table)
    todo = [i for i in range(n_perm) if i not in set(done["perm"])]
    print(f"permutations: {n_perm - len(todo)} done, {len(todo)} to run, {workers} worker(s)", flush=True)
    t0 = time.monotonic()

    def results():
        if workers <= 1 or len(todo) <= 1:
            _G.update(hc=hc, harm=harm, inv=inv, configs=configs, repeats=repeats)
            yield from map(_task, todo)
        else:                                      # fresh processes (no fork of a threaded parent), each with its own fit
            with ProcessPoolExecutor(min(workers, len(todo)), mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_init, initargs=(hc, configs, repeats)) as ex:
                yield from ex.map(_task, todo)

    with open(table, "a") as fh:
        for k, row in enumerate(results(), 1):
            fh.write(",".join(repr(row[c]) for c in cols) + "\n")
            fh.flush()
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} in {time.monotonic() - t0:.0f} s", flush=True)
    out = _read(table)
    out = out[out["perm"] < n_perm].sort_values("perm").reset_index(drop=True)
    assert list(out["perm"]) == list(range(n_perm)), "a permutation is missing or duplicated"
    assert not out.isna().any().any(), "a permutation row is incomplete"
    return out


def summarise(observed, null):
    """The observed statistic against its permutation distribution. ``excess`` is observed minus the null mean;
    the p-values count the null values at least as high (upper) or as low (lower) as the observed, with the usual
    +1 in numerator and denominator."""
    null = np.asarray(null, float)
    q = np.percentile(null, [2.5, 50, 97.5])
    return {"observed": float(observed), "n_perm": int(len(null)), "null_mean": float(null.mean()),
            "null_sd": float(null.std(ddof=1)) if len(null) > 1 else float("nan"),
            "null_p2_5": float(q[0]), "null_median": float(q[1]), "null_p97_5": float(q[2]),
            "null_min": float(null.min()), "null_max": float(null.max()), "excess": float(observed - null.mean()),
            "p_upper": float((1 + (null >= observed).sum()) / (1 + len(null))),
            "p_lower": float((1 + (null <= observed).sum()) / (1 + len(null)))}


def reading(summary, allowance=ALLOWANCE, alpha=ALPHA, floor=DETECT_FLOOR):
    """Gate 1 against the procedure's own chance level, the mean of the reference (model) world. The gate holds if
    the harmonised AUROC of both classifiers is at most ``allowance`` above it. A residual batch signal counts as
    detected for a classifier whose one-sided p is at most ``alpha`` and whose excess is above ``floor`` (the model
    world is slightly low on synthetic data with no such signal, so p alone is too liberal)."""
    ref = {c: summary[key(REFERENCE_WORLD, "harmonised", c)] for c in CLASSIFIERS}
    within = {c: bool(v["excess"] <= allowance) for c, v in ref.items()}
    detected = {c: bool(v["p_upper"] <= alpha and v["excess"] > floor[c]) for c, v in ref.items()}
    verdict = ("does not hold" if not all(within.values()) else
               "holds, residual signal detected" if any(detected.values()) else "holds, no residual signal")
    return {"verdict": verdict, "within_allowance": within, "signal_detected": detected, "allowance": allowance,
            "alpha": alpha, "detect_floor": dict(floor), "reference": REFERENCE_WORLD}


def analyse(hc, n_perm, table, reference=None, configs=CONFIGS, repeats=hp.REPEATS, workers=1):
    harm, inv, err = prepare(hc)
    if err > ROUND_TRIP_TOL:
        raise SystemExit(f"putting the batch effects back does not reproduce the volumes (relative error {err:.2e})")
    pairs = sorted({(m, c) for _, m, c in configs})
    observed = {f"{m}_{c}": statistic(hc, m, c, repeats) for m, c in pairs}
    res = {"flow": {"controls": int(len(hc)), "batches": int(hc["batch"].nunique()), "hc_per_batch": hc["batch"].value_counts().to_dict(),
                    "n_perm": int(n_perm), "repeats": int(repeats), "perm_seed": PERM_SEED},
           "checks": {"round_trip_max_relative_error": err}, "observed": observed}
    if reference is not None:                                       # the 13 Dec run must be reproduced before any permutation
        diff = {k: abs(v - reference["batch_auroc"][k]["mean"]) for k, v in observed.items()}
        res["checks"]["observed_minus_reference_max_abs"] = float(max(diff.values()))
        if max(diff.values()) > REFERENCE_TOL:
            raise SystemExit(f"the observed values do not reproduce the reference run: {diff}")
    perms = run_permutations(hc, harm, inv, n_perm, table, configs, repeats, workers)
    res["null"] = {key(n, m, c): summarise(observed[f"{m}_{c}"], perms[key(n, m, c)]) for n, m, c in configs}
    res["between_references"] = {f"harmonised_{c}": float(perms[key("model", "harmonised", c)].mean() - perms[key("labels", "harmonised", c)].mean())
                                 for c in CLASSIFIERS if {("labels", "harmonised", c), ("model", "harmonised", c)} <= set(configs)}
    res["seconds_per_permutation_median"] = float(perms["seconds"].median())
    if all((REFERENCE_WORLD, "harmonised", c) in configs for c in CLASSIFIERS):
        res["reading"] = reading(res["null"])
    return res


def calibrate(seeds, n_perm, out, repeats=hp.REPEATS, workers=1):
    """How the reference behaves when the truth is known: synthetic data sets whose batch effects are of ComBat's
    own form by construction. For each, the observed harmonised AUROC minus each world's mean; the model world
    should give about zero."""
    configs = [(n, "harmonised", c) for n in NULLS for c in CLASSIFIERS]
    rows = []
    for seed in seeds:
        d, _ = hp.synthetic(seed=seed)
        res = analyse(controls(d), n_perm, Path(out) / f"calibration_seed{seed}.csv", None, configs, repeats, workers)
        rows.append({"seed": seed, **{f"observed_{k}": v for k, v in res["observed"].items()},
                     **{f"excess_{k}": v["excess"] for k, v in res["null"].items()}})
        pd.DataFrame(rows).to_csv(Path(out) / "calibration.csv", index=False)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--derived", default="Imaging/derived")
    ap.add_argument("--ppmi", default="PPMI")
    ap.add_argument("--reference", help="harmonisation_result.json of the frozen test's run (required for a real run)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true", help="dry run on fully synthetic data (reads nothing real)")
    ap.add_argument("--calibrate", type=int, default=0, metavar="K", help="K synthetic data sets (seeds 1001..): observed "
                    "minus each world's mean when ComBat's model is exactly right; reads nothing real")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--repeats", type=int, default=hp.REPEATS)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.calibrate:
        cal = calibrate(range(1001, 1001 + a.calibrate), a.n_perm, out, a.repeats, a.workers)
        for c in [c for c in cal.columns if c.startswith("excess_")]:
            print(f"synthetic calibration, {c[7:]}: observed minus world mean {cal[c].mean():+.3f} (SD {cal[c].std(ddof=1):.3f}, "
                  f"range {cal[c].min():+.3f} to {cal[c].max():+.3f}, {len(cal)} data sets)")
        return cal
    if not a.synthetic and not a.reference:
        raise SystemExit("--reference is required for a real run")
    d, _ = hp.synthetic() if a.synthetic else hp.load(a.derived, a.ppmi)
    reference = None if a.synthetic else json.loads(Path(a.reference).read_text())
    stem = "synthetic_" if a.synthetic else ""
    res = analyse(controls(d), a.n_perm, out / f"{stem}permutations.csv", reference, repeats=a.repeats, workers=a.workers)
    (out / f"{stem}permutation_result.json").write_text(json.dumps(res, indent=1, default=str))
    for c in CLASSIFIERS:
        lab, mod = res["null"][key("labels", "harmonised", c)], res["null"][key("model", "harmonised", c)]
        print(f"{'synthetic dry run: ' if a.synthetic else ''}harmonised {c}: observed {lab['observed']:.3f}; labels permuted: mean "
              f"{lab['null_mean']:.3f} (2.5-97.5 % {lab['null_p2_5']:.3f}-{lab['null_p97_5']:.3f}), excess {lab['excess']:+.3f}, p {lab['p_upper']:.3f}; "
              f"model effects: mean {mod['null_mean']:.3f} ({mod['null_p2_5']:.3f}-{mod['null_p97_5']:.3f}), excess {mod['excess']:+.3f}, p {mod['p_upper']:.3f}")
    r = res["reading"]
    print(f"gate 1 against the procedure's own chance level (model world, allowance {r['allowance']}): {r['verdict']} | within the "
          f"allowance: {r['within_allowance']} | residual signal detected (p <= {r['alpha']} and excess above {r['detect_floor']}): {r['signal_detected']}")
    return res


if __name__ == "__main__":
    main()
