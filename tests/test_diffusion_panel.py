from hashlib import md5

import nibabel as nib
import numpy as np
import pytest

from pie.imaging.diffusion_panel import combined_design, local_signal, shell_tensor
from pie.imaging.diffusion_repeats import posterior_samples, reference_grid, signal_reader
from pie.imaging.dwi_tensor_qc import tensor_measurements
from pie.imaging.freewater_qc import fit_multishell_checked
from pie.imaging.freewater_recovery import recovery_check


def gradients():
    g = np.random.default_rng(27).normal(size=(3, 24))
    g /= np.linalg.norm(g, axis=0)
    return np.repeat([0, 700, 0, 1200], [2, 24, 2, 24]), np.column_stack((np.zeros((3, 2)), g, np.zeros((3, 2)), g))


@pytest.mark.parametrize("fit", [tensor_measurements, fit_multishell_checked])
def test_repeated_collinear_gradients_do_not_identify_a_tensor(fit):
    b, v = gradients()
    v[:] = 0.
    v[0, b > 0] = 1
    y = 1000 * (.75 * np.exp(-b * .001) + .25 * np.exp(-b * .003))
    with pytest.raises(ValueError, match="rank"):
        fit(y[None], b, v)


def test_only_the_retained_shells_can_establish_rank():
    b, v = gradients()
    v[:, b > 0] = np.array([[1], [0], [0]])
    extra = gradients()[1][:, 2:26]
    g = np.column_stack([v, extra])
    b = np.r_[b, np.full(24, 2800)]
    with pytest.raises(ValueError, match="rank"):
        fit_multishell_checked(np.full((2, len(b)), 100.), b, g)


def test_true_zero_shell_tensor_and_constrained_recovery():
    b, v = gradients()
    tensor = np.diag([.0014, .0005, .0005])
    y = 1000 * np.exp(-b * np.einsum("in,ij,jn->n", v, tensor, v))
    r = shell_tensor(np.tile(np.r_[y, 13.], (10, 1)), np.r_[b, 30],
                     np.column_stack([v, [1., 0., 0.]]), np.repeat([1, 2], 5))
    assert r["valid"] == 10 and r["shell"] == 700 and r["directions"] == 24
    assert r["md"] == pytest.approx(.0008)
    assert r["fa"] == pytest.approx(.0009 / np.linalg.norm(np.diag(tensor)))
    recovery = recovery_check(b, v, fractions=[.1, .25, .4], tensor=tensor,
                              snr=None, repeats=1, seed=2, constrained=True)
    for row in recovery["by_fraction"]:
        assert row["accepted"] == 1 and row["mean_absolute_error"] < 1.e-4


def test_combining_runs_preserves_gradient_and_removes_arbitrary_scale():
    b, v = gradients()
    runs = b[:26], b[26:]
    y = np.tile(np.exp(-b * .001) * 1000, (6, 1))
    changed = y.copy()
    changed[:, 26:] *= np.arange(1., 7.)[:, None]
    data, bb, vv = combined_design(changed, b, v, runs)
    np.testing.assert_allclose(data, y)
    np.testing.assert_equal(bb, b)
    np.testing.assert_equal(vv, v)
    with pytest.raises(ValueError, match="run"):
        combined_design(changed, b, v, runs[::-1])
    changed[0, 26] = 0.
    assert np.isnan(combined_design(changed, b, v, runs)[0][0, 26:]).all()


def test_neighborhood_respects_boundaries_missingness_and_geometry():
    b, v = gradients()
    y = np.tile(np.exp(-b * .001) * 1000, (6, 1))
    xyz = np.arange(18).reshape(6, 3) / 3.
    h = np.repeat([1, 2], 3)
    np.testing.assert_allclose(local_signal(y, b, xyz, h), y)
    changed = y.copy()
    changed[0, 5] *= .3
    changed[1, 4] = 0.
    first = local_signal(changed, b, xyz, h)
    assert np.isnan(first[1]).all() and first[2, 5] < y[2, 5]
    np.testing.assert_allclose(first[3:], y[3:])
    np.testing.assert_allclose(first, local_signal(changed, b, xyz[:, ::-1] * [-1, 1, 1] + 9, h))
    with pytest.raises(ValueError):
        local_signal(y, b, xyz, h * 0)


def test_read_only_selected_samples_and_match_nifti_scaling(tmp_path):
    a = np.arange(128, dtype=np.int16).reshape(4, 4, 2, 4)
    image = nib.Nifti1Image(a, np.eye(4))
    image.header.set_slope_inter(1.26325798, 41394.4375)
    nib.save(image, tmp_path / "scaled.nii")
    im = nib.load(tmp_path / "scaled.nii")
    roi = a[..., 0] % 3 == 0
    np.testing.assert_array_equal(signal_reader(im)(roi), np.asarray(im.dataobj)[roi])


def test_multipart_digest_uses_verified_boundary(tmp_path):
    from scripts.external_imaging_inputs import multipart_fingerprint
    a, b = b"abcdefgh", b"ijk"
    p = tmp_path / "dummy"
    p.write_bytes(a + b)
    expected = md5(md5(a).digest() + md5(b).digest()).hexdigest() + "-2"
    assert multipart_fingerprint(p, len(a)) == expected
    assert multipart_fingerprint(p, len(a) - 1) != expected
    with pytest.raises(ValueError):
        multipart_fingerprint(p, 0)


def test_normalized_series_requires_matching_anatomical_reference():
    shape = (5, 5, 5)
    img = nib.Nifti1Image(np.ones((*shape, 10)), np.eye(4))
    zero = np.indices(shape)[0].astype(float)
    labels = (zero > 0).astype(np.uint8)
    mask = nib.Nifti1Image(labels, np.eye(4))
    ref = nib.Nifti1Image(zero, np.eye(4))
    y, support = reference_grid(img, ref, mask)
    np.testing.assert_array_equal(y, zero)
    np.testing.assert_array_equal(support, labels)
    with pytest.raises(ValueError, match="contrast"):
        reference_grid(img, nib.Nifti1Image(np.ones(shape), np.eye(4)), mask)
    with pytest.raises(ValueError, match="grid"):
        reference_grid(img, ref, nib.Nifti1Image(labels, np.diag([1., -1., 1., 1.])))
    with pytest.raises(ValueError, match="binary"):
        reference_grid(img, ref, nib.Nifti1Image(labels * 2, np.eye(4)))


def test_unit_baseline_is_not_anatomy(monkeypatch):
    b, v = gradients()
    shape = (5, 5, 5)
    data = np.ones((*shape, len(b)))
    data[..., b > 0] = .4
    image = nib.Nifti1Image(data, np.eye(4))
    with pytest.raises(ValueError, match="normalized"):
        posterior_samples(image, b, v, template=None, template_mask=None)
    raw = np.indices(shape)[0].astype(float)
    anatomy = nib.Nifti1Image(raw, np.eye(4)), nib.Nifti1Image((raw > 0).astype(np.uint8), np.eye(4))

    def place(reference, mask, *_):
        np.testing.assert_array_equal(reference.dataobj, raw)
        labels = np.zeros(shape, int)
        labels[1, 2, 2] = 171
        labels[3, 2, 2] = 172
        return labels, .95

    monkeypatch.setattr("pie.imaging.diffusion_repeats._placement", place)
    qc, (signals, _, _, _, _) = posterior_samples(image, b, v, template=None, template_mask=None,
                                                   anatomy=anatomy)
    assert qc["zero_median"] == 1 and qc["zero_iqr"] == 0
    np.testing.assert_array_equal(signals[:, b > 0], .4)
