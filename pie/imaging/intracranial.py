"""Opt-in SynthSeg 2.0 intracranial volume and comparison to manual MRI labels.

No changes to the manifest or head-size adjustment. See documentation/clinical_t1_validation.md.
"""
from dataclasses import dataclass
import csv
import os
from pathlib import Path
import subprocess

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np


@dataclass(frozen=True)
class ICVEstimate:
    total_mm3: float
    components_mm3: float
    mask_mm3: float


def read_synthseg_icv(table):
    """Read a single non-parcellated SynthSeg 2.0 subject and verify the soft total.

    The 32 components include CSF and ventricles. Extra parcellation rows or
    columns can double-count cortex and must not enter this check.
    """
    with Path(table).open(newline="") as stream:
        rows = list(csv.reader(stream))
    if len(rows) != 2 or any(len(row)!=34 for row in rows):
        raise ValueError("Expected one non-parcellated SynthSeg 2.0 volume row")
    names = [s.strip().lower() for s in rows[0]]
    if (len(set(names))!=len(names) or names[:2]!=["subject","total intracranial"]
            or not {"csf","left lateral ventricle","right lateral ventricle","brain-stem"}<=set(names)):
        raise ValueError("Unknown SynthSeg structure columns")
    v = np.asarray(rows[1][1:],dtype=float)
    if not np.isfinite(v).all() or (v<0).any() or v[0]<=0 or abs(v[0]-v[1:].sum())>1:
        raise ValueError("Invalid or inconsistent soft intracranial volume")
    return float(v[0]), float(v[1:].sum())


def _geometry(img):
    if len(img.shape)!=3 or img.header.get_xyzt_units()[0] not in ("unknown","mm"):
        raise ValueError("Expected a 3D MRI in millimetres")
    if not np.isfinite(img.affine).all():
        raise ValueError("Nonfinite affine")
    volume = abs(float(np.linalg.det(img.affine[:3,:3])))
    if volume<1.e-6:
        raise ValueError("Singular affine")
    return volume


def _labels(img):
    _geometry(img)
    a = np.asarray(img.dataobj)
    if (not np.isfinite(a).all() or (a<0).any() or not np.equal(a,np.rint(a)).all()
            or not (a>0).any() or not (a==0).any()):
        raise ValueError("Invalid hard segmentation")
    return a


def read_icv_estimate(directory):
    root=Path(directory)
    total, components=read_synthseg_icv(root/"volumes.csv")
    mask=nib.load(root/"synthseg.nii.gz")
    n=int(np.count_nonzero(_labels(mask)))
    return ICVEstimate(total, components, n*_geometry(mask))


def run_synthseg_icv(image, output, *, home=None, python=None, threads=6, timeout=1800):
    """Run the installed, licensed SynthSeg in robust CPU mode on one whole T1.

    Specify a dedicated Python interpreter to run the official Python entry point
    on platforms without compatible bundled binaries. Never modify a prior result.
    """
    fs = home or os.environ.get("PIE_FREESURFER_HOME") or os.environ.get("FREESURFER_HOME")
    if not fs or not isinstance(threads,int) or threads<1:
        raise ValueError("Configure FreeSurfer and a positive thread count")
    fs=Path(fs).resolve()
    src=Path(image).resolve()
    _geometry(nib.load(src))
    out=Path(output).resolve()
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    cmd=([str(python),str(fs/"python"/"scripts"/"mri_synthseg")] if python
         else [str(fs/"bin"/"mri_synthseg")])
    cmd.extend(["--i",str(src),"--o",str(out/"synthseg.nii.gz"),"--robust","--cpu",
                "--threads",str(threads),"--vol",str(out/"volumes.csv")])
    env=dict(os.environ,FREESURFER_HOME=str(fs),TF_USE_LEGACY_KERAS="1")
    if "PIE_FS_LICENSE" in env:
        env["FS_LICENSE"]=env["PIE_FS_LICENSE"]
    with (out/"synthseg.log").open("xb") as log:
        subprocess.run(cmd,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT,
                       timeout=timeout)
    return read_icv_estimate(out)


def compare_icv(image, manual, prediction, labels, *, allowed=None):
    """Compare a hard segmentation against a union of manual intracranial labels.

    Input and manual images must already share the same physical grid.
    The prediction is sampled in that grid with nearest-neighbour interpolation.
    Soft total is never computed from the projected mask.
    """
    native, ref, pred = [nib.load(f) for f in (image,manual,prediction)]
    _geometry(native)
    if native.shape!=ref.shape or not np.allclose(native.affine,ref.affine,atol=1.e-3,rtol=0):
        raise ValueError("Manual reference is not in input space")
    labels=tuple(labels)
    if (not labels or len(set(labels))!=len(labels) or
            any(not isinstance(k,(int,np.integer)) or k<=0 for k in labels)):
        raise ValueError("Specify unique positive intracranial labels")
    seg = _labels(ref)
    if allowed is not None and not set(np.unique(seg)).issubset(allowed):
        raise ValueError("Unexpected reference class")
    truth=np.isin(seg,labels)
    if not truth.any():
        raise ValueError("Empty reference")
    binary=nib.Nifti1Image((_labels(pred)>0).astype(np.uint8),pred.affine)
    projected=np.asarray(resample_from_to(binary,ref,order=0).dataobj)>0
    if not projected.any():
        raise ValueError("Empty projected mask")
    dice=2*np.count_nonzero(projected&truth)/(np.count_nonzero(projected)+np.count_nonzero(truth))
    return dict(manual_mm3=float(truth.sum()*_geometry(ref)),dice=float(dice))


def _ccc(p,t):
    dp,dt=p-p.mean(axis=-1,keepdims=True),t-t.mean(axis=-1,keepdims=True)
    den=(dp*dp+dt*dt).mean(axis=-1)+(p.mean(axis=-1)-t.mean(axis=-1))**2
    return np.divide(2*(dp*dt).mean(axis=-1),den,out=np.full(den.shape,np.nan),where=den>0)


def icv_agreement(estimate_mm3,manual_mm3,*,seed=20261223):
    """One independent pair per person, in fixed order. No exclusions or refitting."""
    p,t=np.asarray(estimate_mm3,float),np.asarray(manual_mm3,float)
    if (p.ndim!=1 or t.shape!=p.shape or len(t)<2 or not np.isfinite([p,t]).all()
            or (p<=0).any() or (t<=0).any()):
        raise ValueError("Need aligned, positive finite pairs from at least two people")
    error=100*(p-t)/t
    diff=(p-t)/1000
    ii=np.random.default_rng(seed).integers(0,len(p),size=(10000,len(p)))
    ccc=_ccc(p[ii],t[ii])
    valid=ccc[np.isfinite(ccc)]
    def interval(values):
        return np.percentile(values,[2.5,97.5]).tolist() if len(values) else None
    def finite(x):
        return float(x) if np.isfinite(x) else None
    return dict(n=len(p),mdape=float(np.median(abs(error))),mdape_ci95=interval(np.median(abs(error[ii]),axis=1)),
                mean_error_pct=float(error.mean()),mean_ci95=interval(error[ii].mean(axis=1)),
                ccc=finite(_ccc(p,t)),ccc_ci95=interval(valid),ccc_estimable=len(valid),
                pearson_r=finite(np.corrcoef(p,t)[0,1]) if p.std()>0 and t.std()>0 else None,
                mean_error_ml=float(diff.mean()),limits_ml=(diff.mean()+np.array([-1,1])*1.96*diff.std(ddof=1)).tolist(),
                within10=int((abs(error)<=10).sum()),max_abs_pct=float(abs(error).max()))
