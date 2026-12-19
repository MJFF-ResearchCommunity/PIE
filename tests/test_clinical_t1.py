"""Synthetic tests for T1 transfer. No external study data are used."""
import numpy as np
import pandas as pd
import nibabel as nib
import pytest
from pie.imaging.t1_reliability import fit_t1_review, NATIVE
from pie.imaging.clinical_t1 import isotropic_t1, paired_transfer_summary, audit_transfer


def test_isotropic_physical_center():
    a=np.diag([-.5,.5,1.,1.])
    a[:3,3]=[17,3,45]
    q=nib.Nifti1Image(np.zeros((140,150,140),np.uint8),a)
    out=isotropic_t1(q)
    center=lambda i: nib.affines.apply_affine(i.affine,(np.array(i.shape)-1)/2)
    np.testing.assert_allclose(center(out),center(q))
    np.testing.assert_allclose(out.header.get_zooms(),1.)
    assert out.affine[0,0] == -1
    with pytest.raises(ValueError):
        isotropic_t1(nib.Nifti1Image(np.zeros((30,30,30,2)),a))


def test_transfer_is_explicit_and_cannot_change_deployment_guard():
    d=pd.DataFrame(np.random.default_rng(1).normal(size=(40,12)),columns=NATIVE)
    d=d.assign(sub=np.repeat(np.arange(20),2),protocol="A",motion=np.tile([0,1],20))
    fit=fit_t1_review(d)
    target=d.iloc[:2].assign(sub=["t1","t2"],protocol="B")
    for trial in (target.assign(protocol="C"),d.assign(protocol="B")):
        with pytest.raises(ValueError):
            audit_transfer(fit,trial,target_protocol="B")
    a=audit_transfer(fit,target,target_protocol="B")
    np.testing.assert_allclose(a.audit_score,fit.apply(target.assign(protocol="A")).motion_score)
    assert a.audit_flag.equals(a.audit_score>=fit.threshold)
    with pytest.raises(ValueError):
        fit.apply(target)


def test_order_and_cutoff_are_separate():
    x=pd.DataFrame(dict(sub=np.repeat(range(18),2),motion=[0,1]*18,
                        audit_score=[1.,2.]*18,audit_flag=1.))
    r=paired_transfer_summary(x,expected=18)
    assert r["ordering_pass"] and not r["cutoff_pass"] and r["auc_ci95"]==[1.,1.]
    assert r["sign_p"]==pytest.approx(.5**18)
    x["audit_flag"]=x.motion.astype(float)
    assert paired_transfer_summary(x,expected=18)["cutoff_pass"]
    x.loc[1,["audit_score","audit_flag"]]=np.nan
    fail=paired_transfer_summary(x,expected=18)
    assert fail["complete_pairs"]==17 and not fail["ordering_pass"]
    with pytest.raises(ValueError):
        paired_transfer_summary(x.iloc[1:],expected=18)


def test_ties():
    x=pd.DataFrame(dict(sub=np.repeat(range(5),2),motion=[0,1]*5,audit_score=1.,audit_flag=0))
    z=paired_transfer_summary(x,expected=5)
    assert z["ties"]==5 and z["auc"]==.5 and z["sign_p"]==1
