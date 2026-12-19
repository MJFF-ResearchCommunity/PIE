"""Read-only diagnostics for eTIV across scanners in a balanced traveller panel.

Estimate how well scanner differences transfer to held-out participants.
No anatomical accuracy is implied. Never substitute corrected values into PIE.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pie.imaging.scanner_offsets import fit_scanner_offsets


def _spreads(x):
    lo = x.min(axis=1)
    return (x.max(axis=1) - lo) / lo


def _summary(x):
    spread = _spreads(x)
    logs = np.log(x)
    rms = np.sqrt(np.mean((logs - logs.mean(axis=1, keepdims=True)) ** 2))
    return dict(log_rms=float(rms), median_gap=float(np.median(spread)), max_gap=float(spread.max()),
                within3=int((spread <= .03).sum()), above10=int((spread > .10).sum()))


def _loo_residuals(centered):
    # Sum across people and subtract the held-out person. Leading axes
    # may contain several different permutations of scanner assignments.
    train = (centered.sum(axis=-2, keepdims=True) - centered) / (centered.shape[-2] - 1)
    return centered - train


def _randomizations(centered, count, seed, observed):
    """Re-fit for every permuted panel. Bound memory use across permutations."""
    denom = np.mean(centered ** 2)
    rng = np.random.default_rng(seed)
    better = 0
    step = max(1, 500_000 // centered.size)
    for i in range(0, count, step):
        keys = rng.random((min(step, count-i), *centered.shape))
        shuffled = np.take_along_axis(centered[None], keys.argsort(axis=2), axis=2)
        residuals = _loo_residuals(shuffled)
        ratio = np.sqrt(np.mean(residuals ** 2, axis=(1, 2)) / denom)
        # Equality is favourable to the null in the presence of numerical ties.
        better += int((ratio <= observed + 1.e-12).sum())
    return better


def etiv_scanner_audit(frame, *, subject="sub", scanner="scanner", volume="eTIV",
                       permutations=9999, seed=20261221):
    """Return aggregates for positive, QC-passing adult eTIV in mm³.

    Requires an already verified panel of at least three people with exactly
    one visit per scanner. Scanner IDs must represent unchanged protocols.
    Leave out all of a participant's scans at once. The randomization
    diagnostic requires exchangeable scanner assignments within person.
    """
    cols = [subject, scanner, volume]
    if len(set(cols)) != 3 or not frame.columns.is_unique or not set(cols).issubset(frame):
        raise ValueError("Need distinct, complete identifiers and a volume")
    if "qc_pass" in frame and not frame["qc_pass"].eq(1).fillna(False).all():
        raise ValueError("Incomplete QC panel")
    if not isinstance(permutations, int) or permutations < 1:
        raise ValueError("Expected a positive permutation count")
    d = frame[cols].copy()
    for key in (subject, scanner):
        x = d[key]
        if x.isna().any() or x.astype(str).str.strip().eq("").any() or x.nunique()!=x.astype(str).nunique():
            raise ValueError("Participant and scanner codes must be unambiguous")
        d[key] = x.astype(str)
    n, k = d[subject].nunique(), d[scanner].nunique()
    if n < 3 or k < 2 or len(d) != n*k or d.duplicated([subject,scanner]).any():
        raise ValueError("Need complete crossing of at least three people and two scanners")
    if (not pd.api.types.is_numeric_dtype(d[volume]) or pd.api.types.is_bool_dtype(d[volume])
            or pd.api.types.is_complex_dtype(d[volume])):
        raise ValueError("Expected numeric eTIV")
    d = d.sort_values([subject, scanner]).reset_index(drop=True)
    x = d[volume].to_numpy(float, na_value=np.nan).reshape(n,k)
    if not np.isfinite(x).all() or (x<=0).any():
        raise ValueError("Need positive finite eTIV")
    logx = np.log(x)
    centered = logx - logx.mean(axis=1, keepdims=True)
    if np.sqrt(np.mean(centered**2)) < 1.e-12:
        raise ValueError("No within-person variation")
    corrected = np.empty_like(x)
    for i, person in enumerate(d[subject].unique()):
        test = d[subject] == person
        model = fit_scanner_offsets(d.loc[~test], [volume], subject=subject, scanner=scanner)
        corrected[i] = model.apply(d.loc[test])[volume].to_numpy(float)
    residuals = _loo_residuals(centered)
    np.testing.assert_allclose(np.log(corrected) - logx.mean(axis=1,keepdims=True),
                               residuals, atol=1.e-12, rtol=0)
    orig, adj = _summary(x), _summary(corrected)
    ratio = adj["log_rms"] / orig["log_rms"]
    better = _randomizations(centered, permutations, seed, ratio)
    return dict(people=n, scanners=k, raw=orig, held_out=adj, log_rms_ratio=ratio,
                smaller_gap=int((_spreads(corrected)<_spreads(x)).sum()), permutations=permutations,
                as_favorable=better, permutation_p=(better+1)/(permutations+1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    raw = args.features.read_bytes()
    if sha256(raw).hexdigest() != args.sha256:
        raise ValueError("Unexpected feature table")
    d = pd.read_csv(BytesIO(raw), dtype={"sub":str,"scanner":str})
    if "qc_pass" not in d:
        raise ValueError("Missing QC decisions")
    print(json.dumps(etiv_scanner_audit(d), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
