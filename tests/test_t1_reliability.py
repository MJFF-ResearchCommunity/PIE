"""T1 review contract checks with synthetic data only."""
import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from pie.imaging import t1_reliability as qc


@pytest.mark.parametrize("source,cols", [("native",qc.NATIVE), ("mriqc",qc.MRIQC)])
def test_model_separation_and_training_only(source, cols):
    rng = np.random.default_rng(17)
    train = pd.DataFrame(rng.normal(size=(50,len(cols))),columns=cols)
    train = train.assign(sub=np.repeat(np.arange(25),2),protocol="A",motion=np.tile([0,1],25))
    train.loc[train.motion==1, cols[0]] += 3
    model = qc.fit_t1_review(train,source=source)
    held = train.iloc[:4].assign(sub=["a","b","c","d"]).drop(columns="motion")
    np.testing.assert_allclose(model.apply(held).motion_score.iloc[0],
                               model.apply(held.iloc[[0]]).motion_score.iloc[0])
    for rows in [train,held.assign(protocol="B"),held.assign(sub=None),
                 held.assign(**{cols[0]:np.nan}),held.drop(columns=cols[-1])]:
        with pytest.raises(ValueError):
            model.apply(rows)
    with pytest.raises(ValueError):
        qc.fit_t1_review(train.iloc[:-1],source=source)


def test_single_pairs_and_consensus():
    assert qc.etiv_consistency([1500]).status=="single"
    assert qc.etiv_consistency([100,103]).status=="stable"
    assert qc.etiv_consistency([100,110]).status=="intermediate"
    assert qc.etiv_consistency([100,120]).review_indices == (0,1)
    assert qc.etiv_consistency([980,1200,1010]).review_indices == (1,)
    assert qc.etiv_consistency([800,980,1210]).status=="discordant"
    for vals in ([],[0],[np.nan],[1,-1],[[2,3]]):
        with pytest.raises(ValueError):
            qc.etiv_consistency(vals)


def test_image_scale_invariance_and_flat_rejection(tmp_path):
    a=np.random.default_rng(5).normal(80,10,(144,164,144)).astype(np.float32)
    a[:7]=0
    def extract(u):
        f=tmp_path/"t.nii"
        nib.save(nib.Nifti1Image(u,np.eye(4)),f)
        return np.array(list(vars(qc.t1_sharpness(f)).values()))
    x=extract(a)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x,extract(2*a),rtol=1e-6)
    with pytest.raises(ValueError):
        extract(a*0)
    with pytest.raises(ValueError):
        extract(a[:70])


def test_ras_mapping_and_invalid_transform(tmp_path):
    ras=np.array([[-1,0,0,128],[0,0,1,-128],[0,-1,0,128],[0,0,0,1.]])
    img=np.zeros((256,)*3,np.uint8)
    img[50:198,58:180,70:200]=1
    mask=tmp_path/"mask.nii"
    nib.save(nib.Nifti1Image(img,ras),mask)
    xfm=tmp_path/"talairach.xfm"
    def measure(a):
        xfm.write_text("Transform_Type = Linear;\nLinear_Transform =\n"+
                       " ".join(map(str,a[:3].ravel()))+";")
        return qc.atlas_alignment(mask,xfm,template=mask)
    m=measure(np.eye(4))
    assert m.mask_dice==1 and m.spill==0 and m.etiv_mm3==qc.ETIV_SCALE and not m.review
    a=np.eye(4)
    a[0,3]=30
    assert measure(a).review
    a[0,0]=-1
    with pytest.raises(ValueError):
        measure(a)
