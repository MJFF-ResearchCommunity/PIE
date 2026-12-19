import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pie.imaging.intracranial import compare_icv, read_synthseg_icv, icv_agreement

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
try:
    import validate_manual_icv as v
finally:
    sys.path.pop(0)


def test_known_soft_sum_and_rejections(tmp_path):
    path=tmp_path/"values.csv"
    cols=["subject","total intracranial","csf","brain-stem","left lateral ventricle",
          "right lateral ventricle"]+[f"label{i}" for i in range(28)]
    def make(n):
        path.write_text(",".join(cols)+"\nexample,"+str(n)+",1"*32+"\n")
    make(32)
    assert read_synthseg_icv(path)==(32,32)
    for n in [30,np.nan,np.inf]:
        make(n)
        with pytest.raises(ValueError):
            read_synthseg_icv(path)


def test_geometry_and_label_sensitivity(tmp_path):
    grid=np.diag([-1.,1.,3.,1.])
    a=np.zeros((20,21,10),np.uint8)
    a[:10]=1
    a[10:12]=10
    a[1:5]=5
    def write(n,d,g):
        name=tmp_path/(n+".nii.gz")
        nib.save(nib.Nifti1Image(d,g),name)
        return name
    src=write("src",a,grid)
    mask=write("mask",(a>0).astype(np.uint8),grid)
    primary=compare_icv(src,src,mask,range(1,10),allowed=range(11))
    assert primary["manual_mm3"]==pytest.approx(10*21*10*3)
    assert primary["dice"]==pytest.approx(20/22)
    assert compare_icv(src,src,mask,range(1,11))["dice"]==1
    with pytest.raises(ValueError):
        compare_icv(src,write("other",a,np.eye(4)),mask,[1])
    with pytest.raises(ValueError):
        compare_icv(src,src,mask,[1],allowed=[0,1,5])


def test_agreement_does_not_confuse_correlation_with_concordance():
    t=np.arange(1200,1430,10)*1000.
    a=icv_agreement(t,t)
    assert a["mdape"]==0 and a["ccc"]==1 and a["within10"]==23
    b=icv_agreement(t*1.2,t)
    assert b["pearson_r"]==pytest.approx(1.) and b["ccc"]<.9 and b["mdape"]==pytest.approx(20.)
    assert b["mean_error_ml"]==pytest.approx(.2*t.mean()/1000.)
    d=dict(standard=a,available=23,expected=23)
    assert v.decision(d,True)=="pass" and v.decision(d,False)=="inconclusive"
    assert v.decision(dict(d,standard=b),True)=="fail"
    for bad in ([np.nan,2],[0,1],[1]):
        with pytest.raises(ValueError):
            icv_agreement(bad,bad)


def test_grid_mapping(tmp_path):
    d=np.zeros((6,6,6),np.uint8)
    d[1:4,1:4,1:4]=1
    src=tmp_path/"a.nii"
    dst=tmp_path/"b.nii"
    nib.save(nib.Nifti1Image(d,np.eye(4)),src)
    nib.save(nib.Nifti1Image(d.repeat(2,axis=0),np.diag([.5,1.,1.,1.])),dst)
    assert compare_icv(src,src,dst,[1])["dice"]==1
