"""Independent support, separated gradient files and paired denominators."""
import nibabel as nib
import numpy as np
import pytest

from pie.imaging.nigral_repeats import assess_support, paired_support, score_sample
from pie.imaging.sparse_dwi import align_linear_runs, linear_protocol, sparse_signal


def sequence():
    rng = np.random.default_rng(2793)
    settings = dict(EchoTime=.08, RepetitionTime=6.308, PhaseEncodingDirection="j-",
                    TotalReadoutTime=.04, encoding="linear")
    runs = []
    for b in [np.r_[0, 100, np.full(6, 500)], np.full(16, 1500)]:
        data = rng.random((8, 8, 8, len(b))).astype(np.float32)
        image = nib.Nifti1Image(data, np.eye(4))
        image.header.set_xyzt_units("mm")
        v = rng.normal(size=(3, len(b)))
        v /= np.linalg.norm(v, axis=0)
        runs.append((image, b, v, settings.copy()))
    return runs


def selected():
    labels = np.repeat([101, 102], [3, 5]).reshape(2, 2, 2)
    return dict(labels=labels, baseline=labels > 0, original=labels > 0, structural=labels > 0,
                y=np.tile([100, 60, 30], (8, 1)).astype(float), schedule=np.array([0, 500, 1500]),
                idx=np.arange(3), affine=np.diag([2., 2., 4., 1.]))


def test_true_baseline_vector_is_cleared_without_reclassifying_low_shell():
    a, b = sequence()
    plan = linear_protocol(a, b)
    assert plan["cleared"] == 1 and np.isclose(np.linalg.norm(a[2][:, 0]), 1.)
    assert plan["v"][:, 0].tolist() == [0, 0, 0]
    assert len(plan["b"]) == 23 and 100 not in plan["b"]
    assert plan["support"]["low_axes"] == 6 and plan["support"]["high_axes"] == 16
    assert not plan["support"]["sampling_ok"]
    a[2][0, 0] = np.nan
    with pytest.raises(ValueError, match="gradient"):
        linear_protocol(a, b)


@pytest.mark.parametrize("key,value", [("encoding", "spherical"), ("PhaseEncodingDirection", "j"),
                                       ("EchoTime", .079), ("RepetitionTime", None),
                                       ("TotalReadoutTime", .037)])
def test_incompatible_contrasts_cannot_be_mixed(key, value):
    a, b = sequence()
    b[3][key] = value
    with pytest.raises(ValueError):
        linear_protocol(a, b)


def test_mismatched_orientation_is_rejected():
    a, b = sequence()
    b[0].affine[0, 0] *= -1
    with pytest.raises(ValueError, match="Incompatible"):
        linear_protocol(a, b)


def test_alignment_keeps_the_measured_reference_and_rotates_once_per_frame(monkeypatch):
    import SimpleITK as sitk

    a, b = sequence()
    transforms = []

    def identity(*args, **kwargs):
        transforms.append(True)
        return sitk.Euler3DTransform()

    monkeypatch.setattr("pie.imaging.sparse_dwi._register_volume", identity)
    im, plan = align_linear_runs(a, b)
    assert len(transforms) == 22
    np.testing.assert_equal(im.dataobj[..., 0], a[0].dataobj[..., 0])
    np.testing.assert_equal(im.dataobj[..., 1:7], a[0].dataobj[..., 2:])
    np.testing.assert_equal(im.dataobj[..., 7:], b[0].dataobj)
    np.testing.assert_allclose(plan["v"], plan["rotated"], atol=1.e-6)


def test_sparse_ratios_are_side_balanced_and_cannot_enter_water_fitter():
    a = selected()
    a["y"][:3, 1:] = [40., 10.]
    r = sparse_signal(a)
    assert r["signal"] == pytest.approx(dict(low=.5, high=.2, ratio=.375))
    assert r["volumes"] == pytest.approx([48., 80.])
    assert r["dual"] and r["original"]
    a.update(refs=np.ones((1000, 1)))
    with pytest.raises(ValueError, match="two fitted"):
        score_sample(a)
    a["y"][0, 0] = 0.
    r = sparse_signal(a)
    assert not r["dual"] and r["original"] and r["unusable"] == 1 and r["signal"]["high"] is None


def test_mask_denominators_and_structural_support_are_separate():
    a = selected()
    masks = {k: a[k] for k in ("original", "baseline", "structural")}
    masks["structural"][0, 0, 0] = False
    result = assess_support(a["labels"], masks, dict(total=8, unusable=0))
    assert result["original"] and not result["dual"] and result["reasons"] == ["structural"]
    with pytest.raises(ValueError, match="denominators"):
        assess_support(a["labels"], masks, dict(total=7, unusable=0))


def test_technical_recovery_does_not_count_as_a_valid_pair_if_one_fit_fails():
    rows = [dict(original=i >= 2, dual=True, reasons=[], mean=.2, issue="", heldout=.1) for i in range(6)]
    rows[3].update(mean=None, issue="fit")
    report = paired_support(rows, required_gains=2)
    assert report["coverage_target"] and report["dual"]["measured"] == 5
    assert not report["dual"]["repeat"]["passed"] and report["dual"]["prediction"]["complete"] == 2
    assert report["dual"]["repeat"]["change_pp"]["complete"] == 1
    with pytest.raises(ValueError):
        paired_support(rows[:5], required_gains=2)


@pytest.mark.parametrize("fault", ["excluded", "high", "frames", "missing", "extra"])
def test_joint_gradient_checks_preserve_all_raw_columns_and_one_reference(fault):
    a, b = sequence()
    if fault == "excluded":
        a[2][:, 1] = 0
    elif fault == "high":
        b[2][:, -1] *= 3
    elif fault == "frames":
        b = (b[0], b[1][:-1], b[2][:, :-1], b[3])
    elif fault == "missing":
        a[1][0] = 100
    else:
        b[1][1] = 0
    with pytest.raises(ValueError, match="gradient"):
        linear_protocol(a, b)
