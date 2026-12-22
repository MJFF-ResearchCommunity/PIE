"""Guard the separation of segmentation, coverage and external anatomical evidence."""
import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import binary_fill_holes

from pie.imaging.dwi import _b0_brain
from pie.imaging.dwi_support import (
    brain_agreement, contrast_support, coverage, dual_support, extract_brain, map_brain,
    otsu_stages, vote_support,
)


def test_vote_needs_two_boolean_inputs_and_two_measured_signals():
    m, n, o = [np.asarray(k, bool).reshape(2, 2, 2) for k in
               ([1, 0, 1, 1, 1, 0, 1, 0], [1, 1, 0, 1, 1, 0, 1, 1], [0, 1, 1, 1, 1, 1, 1, 0])]
    x = np.ones(m.shape)
    y = x.copy()
    x.flat[3], x.flat[4], y.flat[6] = 0., np.inf, np.nan
    assert vote_support(x, y, m, n, o).ravel().tolist() == [True]*3+[False]*5
    with pytest.raises(ValueError):
        vote_support(x, y, m, n, o.astype(int))
    with pytest.raises(ValueError):
        vote_support(x[:, :1], y, m, n, o)


def test_diagnostics_match_production_threshold_and_preserve_topology():
    rng = np.random.default_rng(123)
    x = rng.normal(10., 1., (34, 34, 34)).astype(np.float32)
    x[4:-4, 4:-4, 4:-4] += 100
    x[11:23, 11:23, 11:23] -= 100
    trace = otsu_stages(x)
    np.testing.assert_array_equal(_b0_brain(x), trace["mask"])
    np.testing.assert_array_equal(binary_fill_holes(trace["dilated"]), trace["mask"])
    assert trace["mask"][17, 17, 17] and not trace["mask"][0, 0, 0]
    np.testing.assert_array_equal(trace["raw"], x > trace["threshold"])
    with pytest.raises(ValueError):
        otsu_stages(np.ones_like(x))


def test_measured_coverage_keeps_denominators_and_reports_each_side():
    labels = np.array([101, 101, 102, 102, 102, 0]).reshape(1, 2, 3)
    mask = labels == 102
    assert coverage(labels, dict(test=mask))["test"] == [.6, 0., 1.]
    with pytest.raises(ValueError):
        coverage(labels*(labels != 101), dict(test=mask))
    with pytest.raises(ValueError):
        coverage(labels, dict(test=labels))


def test_map_uses_target_to_source_in_physical_units():
    mask = np.zeros((8, 8, 8), bool)
    mask[4, 3, 1] = True
    image = nib.Nifti1Image(mask.astype(float), np.diag([2., 1., 1., 1.]))
    transform = np.eye(4)
    transform[0, 3] = 2.
    assert np.argwhere(map_brain(mask, image, image, transform)).tolist() == [[3, 3, 1]]
    transform[0, 0] = 2.
    with pytest.raises(ValueError):
        map_brain(mask, image, image, transform)


def test_support_rejects_grid_change_and_missing_arithmetic(monkeypatch, tmp_path):
    data = np.arange(125, dtype=np.float32).reshape(5, 5, 5)
    im = nib.Nifti1Image(data, np.eye(4))
    moved = nib.Nifti1Image(data, np.diag([1., 1., 1.01, 1.]))
    with pytest.raises(ValueError, match="grids"):
        contrast_support(im, moved, tmp_path)
    monkeypatch.setattr("pie.imaging.dwi_support.shutil.which", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="requires dc"):
        extract_brain(im, tmp_path, structural=True)


def test_whole_brain_precision_penalizes_expansion_even_if_local_recall_is_perfect():
    reference = np.zeros((5, 5, 5), bool)
    reference[1:4, 1:4, 1:4] = True
    near = np.zeros_like(reference)
    near[2, 2, 2] = True
    result = brain_agreement(np.ones_like(reference), reference, near)
    assert result == dict(recall=1., precision=27/125, dice=54/152)
    with pytest.raises(ValueError):
        brain_agreement(reference, reference, ~reference)


def test_exploratory_dual_rule_cannot_substitute_signal_or_reduce_coverage():
    observed = dict(total=48, unusable=0)
    assert dual_support(.95, .95, observed)
    assert not dual_support(.949, 1., observed)
    assert not dual_support(1., .949, observed)
    assert not dual_support(1., 1., dict(total=48, unusable=1))
    with pytest.raises(ValueError):
        dual_support(np.nan, 1., observed)
