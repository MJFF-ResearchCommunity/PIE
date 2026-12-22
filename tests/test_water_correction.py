"""Validate the native correction contract without a scanner or FSL installation."""
import json
import shutil

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
from pie.imaging import water_correction as wc


def test_scaled_directions_require_independent_weight_table():
    b = np.r_[0, 500, 1500, 4000]
    g = np.column_stack((np.zeros(3), np.eye(3)))
    scaled = g * np.sqrt(b / 4000)
    assert np.allclose(wc.scaled_directions(b, scaled, maximum=4000), g)
    for values, vectors in [(b[1:], scaled[:, 1:]), (b, g), (b, scaled.T),
                            (b, scaled * .99), (b, scaled * np.nan), (b[:-1], scaled[:, :-1])]:
        with pytest.raises(ValueError):
            wc.scaled_directions(values, vectors, maximum=4000)


def test_phase_check_uses_one_fixed_mask():
    x = np.arange(125.).reshape((5, 5, 5))
    roi = x > 10
    y = np.stack((x, 200 - x), -1)
    z = np.stack((x, x), -1)
    z[~roi] = -1.e6
    a = wc.phase_agreement(y, z, roi)
    assert a["before"] == pytest.approx(-1) and a["after"] == pytest.approx(1)
    for args in ((y, z[:4], roi), (y, z, roi * 1.), (y, y * 0., roi), (y, z, roi & False)):
        with pytest.raises(ValueError):
            wc.phase_agreement(*args)


def test_motion_reports_are_checked(tmp_path):
    shape = (7, 7, 5, 4)
    np.savetxt(tmp_path / "eddy.eddy_parameters", np.zeros((4, 16)))
    np.savetxt(tmp_path / "eddy.eddy_movement_rms", np.ones((4, 2)))
    file = tmp_path / "eddy.eddy_outlier_map"
    flags = np.eye(4, 5)
    np.savetxt(file, flags, header="flags")
    assert wc.eddy_motion(tmp_path, shape) == dict(mean_absolute_rms_mm=1., flagged=4, slice_volumes=20)
    for bad in (flags.T, flags[:, :-1], flags * 2., flags * np.nan):
        np.savetxt(file, bad, header="flags")
        with pytest.raises(ValueError):
            wc.eddy_motion(tmp_path, shape)


def _acquisition():
    def image(shape):
        im = nib.Nifti1Image(np.random.default_rng(54).uniform(1, 5, size=shape), np.eye(4))
        im.header.set_xyzt_units("mm")
        return im
    return (image((7, 7, 5, 4)), image((7, 7, 5)), np.r_[0., 500., 1500., 1500.],
            np.column_stack((np.zeros(3), np.eye(3))),
            dict(PhaseEncodingDirection="j", TotalReadoutTime=.05),
            dict(PhaseEncodingDirection="j-", TotalReadoutTime=.05))


def test_joint_refuses_double_correction_and_unverified_reference(tmp_path):
    raw, rev, b, v, meta, other = _acquisition()
    opts = dict(directory=tmp_path, fsl_dir=tmp_path, raw_is_uncorrected=True)
    for r, table, header in ((rev, v, meta), (raw, v, other), (rev, np.roll(v, 1, axis=1), other)):
        with pytest.raises(ValueError):
            wc.joint_correction(raw, r, b, table, meta, header, **opts)
    with pytest.raises(ValueError, match="raw"):
        wc.joint_correction(*_acquisition(), **dict(opts, raw_is_uncorrected=False))


def test_joint_uses_original_once_and_checks_cache(monkeypatch, tmp_path):
    from pie.imaging import dwi

    config = tmp_path / "etc/flirtsch"
    config.mkdir(parents=True)
    (config / "b02b0_1.cnf").write_text("settings")
    (tmp_path / "etc/fslversion").write_text("test")
    images = _acquisition()
    directory = tmp_path / "outputs"
    calls = []

    def runner(fsl, dest, name, args, threads):
        calls.append(name)
        if name == "topup":
            assert "--nthr=1" in args
            assert np.allclose(np.loadtxt(dest / "acqparams.txt")[:, 1], [1., -1.])
            shutil.copyfile(dest / "pair.nii.gz", dest / "unwarped.nii.gz")
            for key in ("topup_fieldcoef.nii.gz", "topup_movpar.txt"):
                (dest / key).write_bytes(b"field")
        elif name == "eddy_cpu":
            assert set(("--imain=raw.nii.gz", "--topup=topup", "--slm=linear", "--repol",
                        "--niter=5", "--mporder=0", "--ol_type=sw", "--nthr=2")) <= set(args)
            assert np.allclose(nib.load(dest / "raw.nii.gz").dataobj, images[0].dataobj)
            assert np.array_equal(np.loadtxt(dest / "index.txt"), np.ones(4))
            assert np.array_equal(np.loadtxt(dest / "bvals"), images[2])
            shutil.copyfile(dest / "raw.nii.gz", dest / "eddy.nii.gz")
            np.savetxt(dest / "eddy.eddy_rotated_bvecs", np.roll(images[3], 1, axis=0))
            for key in ("eddy_parameters", "eddy_movement_rms", "eddy_outlier_map"):
                (dest / ("eddy." + key)).write_bytes(b"mock")
        else:
            pytest.fail(name)

    monkeypatch.setattr(wc, "_run", runner)
    monkeypatch.setattr(dwi, "_b0_brain", lambda y: y > np.median(y))
    kwargs = dict(directory=directory, fsl_dir=tmp_path, raw_is_uncorrected=True, threads=2)
    for _ in range(2):
        _, rotated = wc.joint_correction(*images, **kwargs)
        assert np.array_equal(rotated, np.roll(images[3], 1, axis=0))
    assert calls == ["topup", "eddy_cpu"]
    assert json.loads((directory / "joint.json").read_bytes())["inputs"]["options"]["slm"] == "linear"
    (directory / "eddy.nii.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="cache"):
        wc.joint_correction(*images, **kwargs)
