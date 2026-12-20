"""Experimental transfer of a frozen T1 quality score and paired evaluation.

This module measures performance on a named external sample. It does not
alter the deployment safeguards in t1_reliability.T1ReviewModel.apply.
"""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from pie.imaging.t1_reliability import NATIVE, _matrix, _subjects, t1_sharpness


def isotropic_t1(image):
    """Linearly resample an entire structural MRI at 1 mm, preserving its centre.

    Retain native axes and physical field of view. Deliberately avoid any
    alignment to a partner scan. Never silently take the first volume of a 4D scan.
    """
    if len(image.shape) != 3 or image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("Expected a 3D structural MRI in mm")
    aff = image.affine
    spacing = np.linalg.norm(aff[:3,:3], axis=0)
    if not np.isfinite(aff).all() or (spacing<.25).any() or (spacing>2.).any():
        raise ValueError("Unsupported geometry")
    basis = aff[:3,:3] / spacing
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1.e-3):
        raise ValueError("Sheared image")
    count = np.array(image.shape)
    shape = np.rint((count-1)*spacing).astype(int)+1
    if (shape>512).any() or (shape<10).any():
        raise ValueError("Unsupported field of view")
    data = np.asarray(image.dataobj,dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite intensity")
    grid = np.eye(4)
    grid[:3,:3] = basis
    grid[:3,3] = aff[:3,3] + aff[:3,:3] @ ((count-1)/2) - basis @ ((shape-1)/2)
    offset = (count-1)/2 - (shape-1)/(2*spacing)
    out = ndimage.affine_transform(data, np.diag(1/spacing),offset=offset,
                                   output_shape=tuple(shape),order=1,mode="nearest",prefilter=False)
    return nib.Nifti1Image(out,grid)


def transfer_measures(path):
    """Return fixed-grid features plus a private content hash to detect voxel reuse."""
    image = nib.load(path)
    scan = isotropic_t1(image)
    data = np.ascontiguousarray(scan.dataobj,dtype="<f4")
    digest = sha256(memoryview(data).cast("B")).hexdigest()
    # The original frozen feature extractor accepts paths only.
    with TemporaryDirectory() as temp:
        name = Path(temp)/"input.nii"
        nib.save(scan,name)
        values = asdict(t1_sharpness(name))
    return dict(**values,voxel_digest=digest)


def audit_transfer(model, frame, *, target_protocol):
    """Project the frozen native model for research, with explicit domain shift.

    Use a distinct study-prefixed participant key. No target fitting, pairing
    or target distribution information is used to compute scores. Returns
    separate experimental columns. Never use this audit as a clinical filter.
    """
    if (tuple(model.columns) != NATIVE or not isinstance(target_protocol,str)
            or not target_protocol.strip() or target_protocol==model._level
            or not _subjects(frame,model.protocol).eq(target_protocol).all()):
        raise ValueError("Specify one distinct external evaluation domain")
    if model._training.intersection(_subjects(frame,model.subject)):
        raise ValueError("Overlapping calibration and evaluation people")
    scores = model._estimator.decision_function(_matrix(frame,NATIVE))
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite external scores")
    return pd.DataFrame(dict(audit_score=scores,audit_flag=scores>=model.threshold),index=frame.index)


def _rate(k,n):
    ci=binomtest(int(k),int(n)).proportion_ci(confidence_level=.95,method="exact")
    return dict(n=int(n),success=int(k),fraction=float(k/n),ci95=[float(ci.low),float(ci.high)])


def independent_review_summary(frame, *, expected, seed=20261219):
    """Audit a fixed review rule on one reader decision per independent person.

    Use participant IDs as the index. A failed acquisition retains its rating
    and has both prediction fields missing. Never infer a replacement flag.
    """
    roster = list(expected)
    if (not roster or not frame.index.is_unique or frame.index.hasnans
            or len(set(roster)) != len(roster) or set(frame.index) != set(roster)):
        raise ValueError("Expected one row per named person")
    if not frame.exclude.isin([0, 1]).all():
        raise ValueError("Expected complete binary exclusion ratings")
    ok = frame.audit_score.notna()
    if not ok.equals(frame.audit_flag.notna()) or not frame.audit_flag[ok].isin([0, 1]).all():
        raise ValueError("Expected matching scores and binary flags")
    data = frame.loc[ok].sort_index()
    score = data.audit_score.to_numpy(float)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite score")
    y = data.exclude.to_numpy(bool)
    flag = data.audit_flag.to_numpy(bool)
    n = len(y)
    out = dict(expected=len(roster), scored=n, exclusions=int(frame.exclude.sum()),
               sensitivity=_rate(flag[y].sum(), y.sum()) if y.any() else None,
               specificity=_rate((~flag[~y]).sum(), (~y).sum()) if (~y).any() else None,
               passed=False, auc=None, auc_ci95=None, usable_draws=0)
    if not y.any() or y.all():
        return out
    out["auc"] = float(roc_auc_score(y, score))
    # Resample whole people. Count negative scores below each positive and
    # half the negatives tied with it, without breaking ties by input order.
    _, bins = np.unique(score, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(10000):
        sample = rng.integers(0, n, n)
        labels = y[sample]
        positives = labels.sum()
        if 0 < positives < n:
            neg = np.bincount(bins[sample[~labels]], minlength=n)
            wins = np.cumsum(neg) - .5 * neg
            draws.append(wins[bins[sample[labels]]].mean() / (n - positives))
    out["usable_draws"] = len(draws)
    if draws:
        out["auc_ci95"] = np.percentile(draws, [2.5, 97.5]).tolist()
        out["passed"] = bool(n == len(roster) and len(draws) >= 9500 and out["auc"] >= .8
                             and out["auc_ci95"][0] > .7 and out["sensitivity"]["fraction"] >= .8
                             and out["specificity"]["fraction"] >= .9)
    return out


def paired_transfer_summary(frame, *, expected, seed=20261222):
    """Evaluate one prespecified condition with one ordered pair per person.

    frame columns are sub, motion (0 reference, 1 affected), audit_score
    and audit_flag. An unreadable image is represented by missing score and
    flag. Never silently treat unpaired data as a fully observed experiment.
    """
    ids = _subjects(frame,"sub")
    if (not frame.motion.isin([0,1]).all() or frame.duplicated(["sub","motion"]).any()
            or len(frame)!=expected*2 or ids.nunique()!=expected or expected<1):
        raise ValueError("Expected exactly one complete inventory pair per person")
    scores=frame.pivot(index="sub",columns="motion",values="audit_score")[[0,1]].sort_index()
    flags=frame.pivot(index="sub",columns="motion",values="audit_flag")[[0,1]].reindex(scores.index)
    if (not scores.isna().equals(flags.isna()) or not flags.fillna(0).isin([0,1]).all().all()
            or np.isinf(scores.to_numpy(float,na_value=np.nan)).any()):
        raise ValueError("Incomplete or invalid predictions")
    valid=scores.notna().all(axis=1)
    n=int(valid.sum())
    stats=dict(expected_pairs=expected,complete_pairs=n,missing_scans=int(scores.isna().sum().sum()),
               ordering_pass=False,cutoff_pass=False)
    if not n:
        return stats
    ref,case=scores.loc[valid].to_numpy(float).T
    f0,f1=flags.loc[valid].to_numpy(float).T
    wins,ties=int((case>ref).sum()),int((case==ref).sum())
    p=float(binomtest(wins,n-ties,alternative="greater").pvalue) if n>ties else 1.
    auc=float(roc_auc_score(np.repeat([0,1],n),np.r_[ref,case]))
    pairwise=(case[:,None]>ref[None,:]).astype(float)+.5*(case[:,None]==ref[None,:])
    np.testing.assert_allclose(auc,pairwise.mean())
    draws=np.random.default_rng(seed).integers(0,n,(10000,n))
    weight=np.zeros((10000,n))
    np.add.at(weight,(np.arange(len(draws))[:,None],draws),1.)
    boot=np.sum((weight@pairwise)*weight,axis=1)/(n*n)
    order=n==expected and wins/n>=.8 and p<.05
    stats.update(ordering_pass=bool(order),cutoff_pass=bool(order and f1.mean()>=.8 and (1-f0).mean()>=.9),
                 higher=_rate(wins,n),ties=ties,sign_p=p,sensitivity=_rate(f1.sum(),n),
                 specificity=_rate((1-f0).sum(),n),auc=auc,auc_ci95=np.percentile(boot,[2.5,97.5]).tolist())
    return stats
