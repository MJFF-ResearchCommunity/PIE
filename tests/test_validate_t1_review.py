"""Synthetic regression tests for the T1 review evaluator."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from pie.imaging import t1_review as review

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import validate_t1_review as v
finally:
    sys.path.pop(0)


def test_cluster_bootstrap_with_ties_and_unrated_class():
    d = pd.DataFrame(dict(sub=list("aabbccdd"), score=[1,3,3,1,3,1,2,2],
                          value=[0.,2.,2.,2.,1.,3.,5.,6.]))
    res = v.cluster_auc(d, "value")
    assert res["auc"] == pytest.approx(4 / 9)
    draws = np.random.default_rng(20261219).integers(0,4,(10000,4))
    val = np.array([2,2,1,0])[draws]
    control = np.array([0,2,3,0])[draws]
    diff = val[:,:,None] - control[:,None,:]
    include = (draws[:,:,None] != 3) & (draws[:,None,:] != 3)
    n = include.sum(axis=(1,2))
    numerator = (((diff > 0) + .5*(diff == 0))*include).sum(axis=(1,2))
    assert res["estimable"] == (n>0).sum()
    np.testing.assert_allclose(res["ci95"], np.percentile(numerator[n>0]/n[n>0], [2.5,97.5]))
    assert not v.cluster_auc(d.assign(score=1), "value")["estimable"]
    with pytest.raises(ValueError):
        v.cluster_auc(d.assign(value=np.nan), "value")


def test_pairs_warning_and_stability_are_separate():
    frame = pd.DataFrame(dict(sub=np.repeat(np.arange(20),2), task=[v.S,v.H]*20,
                              etiv=[100,103]*20, review=False))
    def result():
        return v.reliability(frame)
    assert result()["stable"] and result()["warning_pass"] is None
    frame.loc[1,"etiv"] = 110
    assert result()["within3"] == 19 and result()["above10"] == 0
    frame.loc[1:15:2,"etiv"] = 115
    frame.loc[0:12:2,"review"] = True
    r = result()
    assert not r["stable"] and r["warning_pass"]
    assert (r["above10"],r["detected"],r["consistent_scans"]) == (8,7,24)
    frame.loc[16,"review"] = True
    assert result()["warning_pass"] is False
    frame.loc[1,"etiv"] = np.nan
    assert result()["warning_pass"] is None and result()["complete_pairs"] == 19


def test_join_and_prediction_lock(tmp_path):
    path = tmp_path / "preds.csv"
    path.write_text("name,value\na_T1w,2\nb_T1w,3\n")
    digest = sha256(path.read_bytes()).hexdigest()
    d = v.table(path, digest)
    aux = pd.DataFrame(dict(bids_name=["b_T1w.nii.gz","a_T1w.nii.gz"],score=[1,3]))
    assert v.join(d,aux).score.tolist() == [3,1]
    for bad in (aux.iloc[:1], aux.assign(bids_name="same"), aux.assign(bids_name=["x","y"])):
        with pytest.raises(ValueError):
            v.join(d,bad)
    with pytest.raises(FileExistsError):
        v.write_once(path,b"replacement")
    path.write_text("edited")
    with pytest.raises(ValueError):
        v.table(path,digest)


def test_folder_incomplete_and_bad_atlas(tmp_path,monkeypatch):
    r = review.review_t1_folder(tmp_path)
    assert not r.complete and r.review and not r.segmentation_pass and not r.etiv_pass
    out = tmp_path / review.fastsurfer.STATS_FILE
    out.parent.mkdir()
    lines = ["# Measure BrainSeg, BrainSegVol, Volume, 700000, mm^3"]
    lines += ["1 1 10 10 " + c[4:] for c in review.manifest.T1_NONEMPTY_VOLUMES]
    out.write_text("\n".join(lines))
    monkeypatch.setattr(review.fastsurfer,"valid_etiv",lambda mri:1500000.)
    bad = tmp_path/"template.mgz"
    bad.write_bytes(b"invalid")
    r = review.review_t1_folder(tmp_path,template=bad)
    assert r.segmentation_pass and r.etiv_pass and r.review and not r.complete
    a = review.AtlasAlignment(1500000.,.89,.90,.07,0.,1.,1.,1.)
    monkeypatch.setattr(review,"atlas_alignment",lambda *args,**kwargs:a)
    r = review.review_t1_folder(tmp_path)
    assert r.complete and not r.review
    out.write_text("\n".join(lines[:-1]))
    assert not review.review_t1_folder(tmp_path).segmentation_pass
    monkeypatch.setattr(review.fastsurfer,"valid_etiv",lambda mri:1100000.)
    with pytest.raises(RuntimeError):
        review.review_t1_folder(tmp_path)
