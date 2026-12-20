"""Known geometry, side-specific outcomes and the individual segmentation model."""
import nibabel as nib
import numpy as np
import pytest

from pie.imaging.individual_nigra import (
    CROP, PATCH, SHAPE, compare_manual, largest_sides, normalized_patch, require_grid,
    segmenter, side_metrics, training_loss,
)
from pie.imaging.nigra_evidence import segmentation_report

GRID = np.diag([-2/3, 2/3, 2., 1.])


def test_sides_components_and_uncropped_truth():
    p = np.zeros(PATCH)
    p[15, 6, 7] = 1.
    p[25, 6, 7] = .5
    p[26, 7, 8] = .75
    p[52, 4:8, 9] = .99
    patch = largest_sides(p)
    assert patch[15, 6, 7] == 0
    assert (patch == 11).sum() == 2 and (patch == 12).sum() == 4
    manual = np.zeros(SHAPE, np.uint8)
    manual[CROP] = patch
    manual[109, 132, 22] = 11
    ref = nib.Nifti1Image(manual, GRID)
    m = compare_manual(patch, ref, GRID)
    assert m["right"]["dice"] == pytest.approx(.8)
    assert m["left"] == dict(present=True, mm=0., containment=1., dice=1.)
    manual[:] = np.where(manual == 11, 12, np.where(manual == 12, 11, 0))
    with pytest.raises(ValueError, match="laterality"):
        compare_manual(patch, ref, GRID)
    p[1, 2, 3] = np.nan
    with pytest.raises(ValueError):
        largest_sides(p)


def test_posterior_is_physical_and_centers_are_millimeters():
    p = np.array([[1, j, 10] for j in range(4)])
    m = side_metrics(p, p[1:], GRID)
    assert m["containment"] == .5
    assert m["dice"] == pytest.approx(6/7)
    assert m["mm"] == pytest.approx(1/3)
    assert side_metrics(p, p + [0, 0, 2], GRID)["mm"] == 4
    assert side_metrics(p, p[1:], GRID @ np.diag([1, -1, 1, 1]))["containment"] == 1
    assert not side_metrics(p[:0], p, GRID)["present"]
    with pytest.raises(ValueError, match="Empty"):
        side_metrics(p, p[:0], GRID)
    with pytest.raises(ValueError, match="unique"):
        side_metrics(p, np.repeat(p, 2, axis=0), GRID)


def test_channel_normalization_and_grid_guard():
    data = np.zeros(SHAPE, np.float32)
    image = nib.Nifti1Image(data, GRID)
    with pytest.raises(ValueError, match="contrast"):
        normalized_patch(image, GRID)
    data[CROP] = np.arange(PATCH[0])[:, None, None]
    x = normalized_patch(image, GRID)
    data[CROP] = data[CROP]*2 - 10
    np.testing.assert_allclose(x, normalized_patch(image, GRID))
    with pytest.raises(ValueError):
        require_grid(nib.Nifti1Image(data, np.abs(GRID)))
    shifted = GRID.copy()
    shifted[0, -1] += .1
    with pytest.raises(ValueError):
        normalized_patch(image, shifted)


def test_complete_panel_requires_both_sides_in_every_case():
    def row(dice):
        return {name: dict(present=True, dice=dice, containment=.75, mm=2.5)
                for name in ("left", "right")}
    sample = {"individual": [row(.8) for _ in range(100)], "prior": [row(.45) for _ in range(100)]}
    r = segmentation_report(sample)
    assert r["passed"] and r["individual"]["successes"] == 100
    assert r["gain"]["ci"] == pytest.approx([.35, .35])
    sample["individual"][0]["right"] = dict(present=False, dice=0., containment=0., mm=None)
    r = segmentation_report(sample)
    assert not r["passed"] and r["individual"]["successes"] == 99
    sample["individual"][1]["right"]["containment"] = .74
    sample["individual"][1]["left"]["mm"] = 2.6
    report = segmentation_report(sample, describe_failures=True)
    assert report["individual"]["descriptive"] == dict(
        fail_any=2, fail_both=1, fail_either_side=dict(dice=1, mm=2, posterior_containment=2))
    sample["prior"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        segmentation_report(sample)


def test_anisotropic_segmenter_and_loss():
    import torch
    with torch.random.fork_rng(devices=[]):
        net = segmenter()
        x = torch.zeros(1, 3, *PATCH[::-1])
        with pytest.raises(ValueError):
            net(x[:, :2])
        y = net(x)
        assert y.shape == (1, 1, *PATCH[::-1])
        loss = training_loss(y, torch.zeros_like(y))
        assert torch.isfinite(loss)
        loss.backward()
        grad = net.final.weight.grad
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0
