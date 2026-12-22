import nibabel as nib
import numpy as np
import pytest

from pie.imaging.individual_nigra import CROP, PATCH, SHAPE, segmenter
from pie.imaging.nigral_sampling import ORIGIN, b0_to_source, project_posterior, sampling_control
from pie.imaging.nigral_transfer import distillation_targets, scaled_t1, student_predictions

GRID = np.diag([-2/3, 2/3, 2., 1.])


def patch_pair():
    labels = np.zeros(PATCH, np.uint8)
    labels[11:23, 10:22, 4:10] = 11
    labels[53:65, 12:24, 4:10] = 12
    return labels


def test_native_identity_preserves_codes_and_exact_posterior_half():
    patch = patch_pair()
    local = GRID.copy()
    local[:3, 3] = nib.affines.apply_affine(GRID, ORIGIN)
    labels, qc = project_posterior(patch, GRID, PATCH, local, np.eye(4))
    expected = np.zeros(PATCH, int)
    expected[11:23, 10:16, 4:10] = 102
    expected[53:65, 12:18, 4:10] = 101
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_allclose(qc["shift_mm"], 0., atol=1e-10)
    assert qc["centers"][0][0] < qc["centers"][1][0]


def test_rotated_physical_frames_and_independent_containment():
    patch = patch_pair()
    local = GRID.copy()
    local[:3, 3] = nib.affines.apply_affine(GRID, ORIGIN)
    # The visit and reference axes differ by a proper in-plane rotation and translation.
    ref_to_t1 = np.array([[0., -1, 0, 11], [1, 0, 0, 4], [0, 0, 1, 5], [0, 0, 0, 1]])
    scan_to_t1 = ref_to_t1.copy()
    scan_to_t1[:3, 3] += [-2., 0., 0.]
    mapping = b0_to_source(ref_to_t1, scan_to_t1)
    np.testing.assert_allclose(mapping[:3, 3], [0, 2, 0])
    data, qc = project_posterior(patch, GRID, PATCH, local, mapping)
    assert np.min(np.argwhere(data == 102)[:, 1]) == 7
    assert np.min(np.argwhere(data == 101)[:, 1]) == 9
    assert max(qc["shift_mm"]) < 1e-9
    a = np.zeros(SHAPE, np.uint8)
    a[CROP] = patch
    out = sampling_control(patch, nib.Nifti1Image(a, GRID))
    for side in out.values():
        assert side["containment"] > .8 and side["mm"] <= 1
    a[a == 11] = 0
    assert sampling_control(patch, nib.Nifti1Image(a, GRID))["right"]["containment"] == 0


@pytest.mark.parametrize("matrix", [np.diag([-1., 1., 1., 1.]), np.diag([2., 1., 1., 1.]),
                                     np.full((4, 4), np.nan), np.zeros((4, 4))])
def test_reject_bad_physical_transforms(matrix):
    with pytest.raises(ValueError):
        b0_to_source(np.eye(4), matrix)


def test_projection_rejects_truncation_empty_side_and_empty_brain():
    patch = patch_pair()
    with pytest.raises(ValueError, match="field of view"):
        project_posterior(patch, GRID, PATCH, GRID, np.eye(4))
    with pytest.raises(ValueError, match="brain coverage"):
        project_posterior(patch, GRID, SHAPE, GRID, np.eye(4), brain=np.zeros(SHAPE, bool))
    patch[patch == 12] = 0
    with pytest.raises(ValueError, match="Missing"):
        project_posterior(patch, GRID, SHAPE, GRID, np.eye(4))


def test_student_sees_only_one_channel_and_teacher_is_frozen():
    import torch
    x = torch.ones(2, 3, 3, 3, 3, requires_grad=True)
    truth = torch.zeros_like(x[:, :1])
    truth[1] = 1
    y = distillation_targets(lambda a: a[:, :1]*0, x, truth)
    assert not y.requires_grad
    torch.testing.assert_close(y, truth*.75 + .125)
    with pytest.raises(ValueError):
        distillation_targets(lambda a: a, x, truth)
    with torch.random.fork_rng(devices=[]):
        model = segmenter(contrasts=1)
        with pytest.raises(ValueError):
            student_predictions(model, x.detach())
        with pytest.raises(ValueError):
            segmenter(contrasts=2)
        out = student_predictions(model, torch.ones(1, 1, *PATCH[::-1]))
        assert out.shape == (1, *PATCH)
        assert set(np.unique(out)) <= {0, 11, 12}


def test_t1_scaling_is_gain_invariant():
    v = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    def image(data):
        return nib.Nifti1Image(data, np.eye(4))

    # Linear interpolation at 0.98 * (27 - 1) equals 25.48 before scaling.
    expected = v.astype(np.float64) / 25.48
    np.testing.assert_allclose(scaled_t1(image(v)), expected)
    np.testing.assert_allclose(scaled_t1(image(v * 3.)), expected)
    np.testing.assert_array_equal(scaled_t1(image(v)), scaled_t1(image(v * 2.)))
    np.testing.assert_array_max_ulp(scaled_t1(image(v)), scaled_t1(image(v * 3.)), maxulp=1)
    with pytest.raises(ValueError):
        scaled_t1(image(v*0))


def test_projected_two_shell_water_recovers_equal_side_mean_and_rejects_dropout():
    from pie.imaging.nigral_alignment import posterior_estimate

    # Each 2 mm voxel spans three in-plane label voxels. Different region
    # depths give 24 left and 16 right samples, with distinct known fractions.
    patch = np.zeros(PATCH, np.uint8)
    patch[12:24, 9:21, 4:6] = 11
    patch[54:66, 9:21, 4:7] = 12
    target = np.diag([-2., 2., 2., 1.])
    target[:3, 3] = nib.affines.apply_affine(GRID, ORIGIN + [1, 1, 0])
    shape = (27, 16, 16)
    labels, _ = project_posterior(patch, GRID, shape, target, np.eye(4))
    expected = np.zeros(shape, np.int16)
    expected[4:8, 3:5, 4:6] = 102
    expected[18:22, 3:5, 4:7] = 101
    np.testing.assert_array_equal(labels, expected)

    directions = np.random.default_rng(12).normal(size=(3, 30))
    directions /= np.linalg.norm(directions, axis=0)
    vectors = np.column_stack([np.zeros((3, 3)), directions, directions])
    bvals = np.repeat([0, 700, 1200], [3, 30, 30])
    tissue = np.exp(-bvals * (np.array([.0012, .0005, .0004]) @ vectors**2))
    water = np.exp(-bvals * .003)
    signal = np.zeros((*shape, len(bvals)), dtype=np.float32)
    signal[expected == 101] = 1000 * (.9 * tissue + .1 * water)
    signal[expected == 102] = 1000 * (.7 * tissue + .3 * water)
    image = nib.Nifti1Image(signal, target)
    out = posterior_estimate(image, bvals, vectors, labels)
    assert out["valid"] == out["total"] == [24, 16]
    assert out["value"] == pytest.approx(.2, abs=1e-5)
    signal[4, 3:5, 4:6, 3] = 0
    failed = posterior_estimate(image, bvals, vectors, labels)
    assert failed["valid"] == [24, 12] and failed["value"] is None
