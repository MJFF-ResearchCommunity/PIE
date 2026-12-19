"""Data-free checks for native WMH prediction and reference environment detection."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pie.imaging import flair, wmh, wmh_runtime as runtime


def image(values, affine=None):
    img = nib.Nifti1Image(values, np.eye(4) if affine is None else affine)
    img.header.set_xyzt_units("mm")
    return img


def phantom():
    pixels = np.full((31, 31, 11), 50, dtype=np.float32)
    mask = np.zeros_like(pixels, np.uint8)
    mask[15, 15, 5] = 1
    pixels[15:20, 15, 5] = 200
    pixels[15, 15, 6] = 200
    pixels[12, 15, 5] = 200
    return pixels, mask


def test_boundary_is_connected_and_uses_mm():
    pixels, seed = phantom()
    original = seed.copy()
    result, near = wmh.grow_boundary(pixels, seed, (1, 1, 4))
    assert result.sum() == 4 and result[18,15,5] and not result[19,15,5]
    assert not near[15,15,6] and not result[12,15,5]
    assert np.array_equal(seed, original)
    assert not wmh.grow_boundary(pixels, 0*seed, (1,1,1))[0].any()
    assert np.array_equal(wmh.grow_boundary(0*pixels, seed, (1,1,1))[0], seed)
    for mask, vox in [(seed*2, (1,1,1)), (seed, (np.nan,1,1)), (seed, (0,2,3)), (seed[1:], (1,1,1))]:
        with pytest.raises(ValueError):
            wmh.grow_boundary(pixels, mask, vox)


def test_prediction_flip_and_non_overwrite(tmp_path):
    pixels, mask = phantom()
    a = np.diag([1.,1.,4.,1.])
    raw, seed, out = tmp_path/"raw.nii.gz", tmp_path/"seed.nii.gz", tmp_path/"masks"
    nib.save(image(pixels, a), raw)
    nib.save(image(mask, a).as_reoriented(np.array([[0,-1],[1,1],[2,1]])), seed)
    info = wmh.predict(raw, out, seed=seed)
    assert info["seed_ml"] == .004 and info["candidate_ml"] == .016
    assert json.loads((out/"summary.json").read_text()) == info
    assert np.array_equal(nib.load(out/"seed.nii.gz").dataobj, mask)
    with pytest.raises(FileExistsError):
        wmh.predict(raw, out, seed=seed)
    with pytest.raises(ValueError):
        wmh.predict(raw, tmp_path/"b", seed=seed, fastsurfer_dir=tmp_path)
    a[0,3] = .01
    nib.save(image(mask,a),seed)
    with pytest.raises(ValueError, match="grid"):
        wmh.predict(raw,tmp_path/"invalid",seed=seed)
    assert not (tmp_path/"invalid").exists()


def test_fresh_inference_restores_native_grid(tmp_path,monkeypatch):
    pixels, mask = phantom()
    raw = tmp_path/"scan.nii.gz"
    nib.save(image(pixels), raw)
    mri = tmp_path/"mri"
    mri.mkdir()
    nib.save(nib.MGHImage(pixels,np.eye(4)),mri/"orig.mgz")
    def infer(path, t1, work, *, prep, fastsurfer_dir):
        assert prep == "fastsurfer" and fastsurfer_dir == tmp_path
        work.mkdir()
        nib.save(image(pixels),work/"FLAIR.nii.gz")
        return image(mask*.5)
    monkeypatch.setattr(flair,"run_truenet",infer)
    info = wmh.predict(raw,tmp_path/"out", fastsurfer_dir=tmp_path)
    assert info["seed_ml"] == .001 and info["seed_source"] == "truenet_mwsc_fastsurfer_0.5"


@pytest.fixture
def reference(monkeypatch,tmp_path):
    monkeypatch.setattr(runtime.host,"machine",lambda: "x86_64")
    monkeypatch.setattr(runtime.host,"binary_arch",lambda _: "x86_64")
    monkeypatch.setattr(runtime,"_arm_kernel",lambda:False)
    monkeypatch.setattr(runtime,"_gpu",lambda:{"device":"test"})
    monkeypatch.setattr(runtime,"_versions",lambda _:dict(runtime.REFERENCE_VERSIONS))
    monkeypatch.setattr(runtime,"gettempdir",lambda:"/tmp")
    monkeypatch.setattr(runtime.sys,"platform","linux")
    monkeypatch.setattr(flair,"FSLDIR",str(tmp_path))
    monkeypatch.setattr(flair,"TRUENET_MODELS",tmp_path)
    monkeypatch.setattr(flair,"BIN",tmp_path)
    monkeypatch.setattr(runtime.fastsurfer,"PYTHON",tmp_path/"python")
    monkeypatch.setattr(runtime.fastsurfer,"FASTSURFER_HOME",tmp_path)
    for path in ("recon_surf/N4_bias_correct.py","FastSurferCNN/segstats.py","FastSurferCNN/config/FreeSurferColorLUT.txt"):
        (tmp_path/path).parent.mkdir(exist_ok=True,parents=True)
        (tmp_path/path).touch()
    monkeypatch.setattr(runtime,"_digest",lambda f:runtime.REFERENCE_FILES[f.relative_to(tmp_path).as_posix()])
    monkeypatch.setattr(runtime.os,"access",lambda *a,**kw:True)


def test_preflight_emulation_and_corruption(reference,monkeypatch):
    assert runtime.preflight()["reference_match"]
    monkeypatch.setattr(runtime,"_arm_kernel",lambda:True)
    assert not runtime.preflight()["reference_match"]
    monkeypatch.setattr(runtime,"_arm_kernel",lambda:False)
    monkeypatch.setattr(runtime,"_digest",lambda f:"changed")
    assert len(runtime.preflight()["issues"]) == 7


def test_preflight_exit_code(reference,monkeypatch,capsys):
    monkeypatch.setattr(runtime,"_gpu",lambda:None)
    assert wmh.main(["preflight"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["gpu"] is None and not report["reference_match"]
    assert not any(str(Path.home()) in str(x) for x in report.values())
