"""Paired, independent-person WMH evaluation. This module does not perform inference."""
from collections.abc import Mapping

import numpy as np

from .icv_reliability import _icc_a1
from .wmh import _native_seed


def _case(reference, seed, revision):
    if reference.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Reference requires known millimetre units")
    ml = abs(np.linalg.det(reference.affine[:3, :3])) / 1000
    if not np.isfinite(ml) or ml <= 0:
        raise ValueError("Invalid geometry")
    ref = _native_seed(reference, reference)
    count = int(ref.sum())
    out = [count * ml]
    for image in (seed, revision):
        if image is None:
            out.extend([np.nan, 0. if count else np.nan])
            continue
        if image.header.get_xyzt_units()[0] != "mm":
            raise ValueError("Prediction requires known millimetre units")
        mask = _native_seed(reference, image)
        size = int(mask.sum())
        dice = 2 * (mask & ref).sum() / (count + size) if count else np.nan
        out.extend([size * ml, dice])
    return out


def _comparison(values, draws):
    def finite_stats(a, samples):
        valid = samples[np.isfinite(samples)]
        return dict(point=float(a) if np.isfinite(a) else None, draws=len(valid),
                    ci95=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None)

    stats = {}
    for name, x, y in (("seed", values[0], draws[0]), ("revision", values[1], draws[1]),
                       ("change", values[1] - values[0], draws[1] - draws[0])):
        stats[name] = finite_stats(x, y)
    return stats


def paired_wmh_audit(cases, *, expected, seed=20261219):
    """One (binary reference, seed, revision) NIfTI tuple per planned person.

    Supply None for failed predictions. Missing references or unverified grids
    block the comparison. Return aggregates only. The caller must check all
    acquisition identities, permissions, independence and disclosure controls.
    """
    roster = list(expected)
    if (len(roster) < 2 or not isinstance(cases, Mapping) or len(set(roster)) != len(roster)
            or any(not isinstance(k, str) or not k.strip() for k in roster)
            or set(cases) != set(roster)):
        raise ValueError("Expected one matched case per planned person")
    data = np.array([_case(*cases[k]) for k in sorted(roster)])
    ref = data[:, 0]
    positive = ref > 0
    n = len(data)
    ix = np.random.default_rng(seed).integers(0, n, size=(10000, n))
    ns = positive[ix].sum(axis=1)
    output = dict(n=n, positive=int(positive.sum()), low_positive=int(((ref < 5) & positive).sum()))
    dice, d_boot, icc, i_boot = [], [], [], []
    for method, pred, scores in (("seed", data[:, 1], data[:, 2]), ("revision", data[:, 3], data[:, 4])):
        ok = np.isfinite(pred)
        err = pred[ok] - ref[ok]
        empty = pred[ok & ~positive]
        low = (ref < 5) & positive
        output[method] = dict(failed=int((~ok).sum()), empty_scored=len(empty),
                              mean_empty_fp_ml=float(empty.mean()) if len(empty) else None,
                              low_dice=float(scores[low].mean()) if low.any() else None,
                              mae_ml=float(np.abs(err).mean()) if len(err) else None,
                              bias_ml=float(err.mean()) if len(err) else None,
                              limits_ml=(err.mean() + np.array([-1.96, 1.96]) * err.std(ddof=1)).tolist()
                              if len(err) > 1 else None)
        dice.append(scores[positive].mean() if positive.any() else np.nan)
        d_boot.append(np.divide(np.nansum(scores[ix], axis=1), ns, where=ns > 0,
                                out=np.full(len(ns), np.nan)))
        pairs = np.column_stack((ref, pred))
        icc.append(_icc_a1(pairs[ok]).item() if ok.sum() > 1 else np.nan)
        samples = np.full(len(ix), np.nan)
        # Keep the same people on every draw even when a method fails.
        valid = ok[ix]
        for count in np.unique(valid.sum(axis=1)):
            if count < 2:
                continue
            pos = valid.sum(axis=1) == count
            subset = ix[pos][valid[pos]].reshape(-1, count)
            samples[pos] = _icc_a1(pairs[subset])
        i_boot.append(samples)
    output["dice"] = _comparison(dice, d_boot)
    output["icc"] = _comparison(icc, i_boot)
    return output


def edinburgh_screen(report):
    """Strict small-panel screen. No clinical or cross-scanner inference."""
    if report["n"] != 20 or any(report[k]["failed"] for k in ("seed", "revision")):
        return False
    for metric, floor in (("dice", .70), ("icc", .85)):
        for field, threshold in (("revision", floor), ("change", 0)):
            row = report[metric][field]
            if row["draws"] < 9500 or row["ci95"] is None or not row["ci95"][0] > threshold:
                return False
    return True
