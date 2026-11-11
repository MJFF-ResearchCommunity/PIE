"""G1 runner (scripts/run_flair_wmh_g1.py) on synthetic images and a fake listing; no challenge file is read."""
import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("run_flair_wmh_g1", Path(__file__).resolve().parent.parent / "scripts" / "run_flair_wmh_g1.py")
g1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g1)

# a label grid in a non-standard orientation (axes permuted and flipped), as a challenge FLAIR can be stored
AFF = np.array([[0, 0, -1.0, 90], [-0.96, 0, 0, 120], [0, 3.0, 0, -40], [0, 0, 0, 1]])


def _pair(rng, shape=(20, 9, 16)):
    flair = nib.Nifti1Image(rng.normal(100, 20, shape).astype(np.float32), AFF)
    ref = np.zeros(shape, np.uint8)
    ref[3:6, 2:4, 5:9], ref[12:14, 5:7, 2:4], ref[15, 1, 12] = 1, 1, 2
    return flair, nib.Nifti1Image(ref, AFF)


def test_to_label_grid_inverts_a_reorientation_exactly_and_refuses_other_grids():
    rng = np.random.default_rng(0)
    flair, ref = _pair(rng)
    can = nib.as_closest_canonical(flair)                         # what fslreorient2std does: permute and flip only
    assert can.shape != flair.shape
    assert np.array_equal(g1.to_label_grid(can, ref), flair.get_fdata())
    off = can.affine.copy()
    off[:3, 3] += 1.0                                             # same orientation, one voxel off
    with pytest.raises(RuntimeError, match="not an axis permutation"):
        g1.to_label_grid(nib.Nifti1Image(np.asanyarray(can.dataobj), off), ref)


def test_score_on_a_reoriented_prediction_equals_mask_metrics_on_the_label_grid(tmp_path):
    rng = np.random.default_rng(1)
    flair, ref = _pair(rng)
    folder, tn = tmp_path / "Utrecht" / "1", tmp_path / "tn"
    (folder / "orig").mkdir(parents=True)
    tn.mkdir()
    nib.save(flair, folder / "orig" / "FLAIR.nii.gz")
    nib.save(ref, folder / "wmh.nii.gz")
    nib.save(nib.as_closest_canonical(flair), tn / "FLAIR.nii.gz")
    truth = np.asanyarray(ref.dataobj) == 1
    pred = truth.copy()
    pred[3:6, 2:4, 5] = False                                     # a partial miss
    pred[15, 1, 12] = pred[0, 0, 0] = True                        # a label-2 voxel (ignored) and a false positive
    prob = nib.as_closest_canonical(nib.Nifti1Image(np.where(pred, 0.8, 0.2).astype(np.float32), AFF))
    m, on_grid = g1.score(folder, tn, prob)
    assert np.array_equal(on_grid, pred)
    assert m == g1.wmh_analysis.mask_metrics(np.asanyarray(ref.dataobj), pred, float(np.prod(ref.header.get_zooms())))
    nib.save(nib.Nifti1Image(np.asanyarray(nib.load(tn / "FLAIR.nii.gz").dataobj)[::-1].copy(), nib.load(tn / "FLAIR.nii.gz").affine),
             tn / "FLAIR.nii.gz")                                 # a prepared FLAIR that does not map onto orig/FLAIR
    with pytest.raises(RuntimeError, match="voxel for voxel"):
        g1.score(folder, tn, prob)


def test_run_refuses_an_incomplete_download(tmp_path):
    for site, n in g1.N_TEST.items():
        for i in range(n):
            for f in g1.TEST_FILES:
                (tmp_path / "test" / site / str(i) / f).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / "test" / site / str(i) / f).touch()
    subjects = g1.test_subjects(tmp_path)
    assert len(subjects) == 110 and subjects[-1][1] == "Amsterdam_PhilipsIngenuityPETMR3T"
    (tmp_path / "test" / "Singapore" / "7" / "wmh.nii.gz").unlink()
    with pytest.raises(SystemExit, match="1 files missing"):
        g1.test_subjects(tmp_path)


def test_fetch_selects_only_the_files_g1_uses():
    f = lambda d, n: {"directoryLabel": d, "label": n, "dataFile": {"id": 1}}  # noqa: E731
    listing = [f("test/Utrecht/1/orig", "FLAIR.nii.gz"), f("test/Utrecht/1/orig", "3DT1.nii.gz"), f("test/Utrecht/1", "wmh.nii.gz"),
               f("test/Utrecht/1/orig", "T1.nii.gz"), f("test/Utrecht/1/pre", "FLAIR.nii.gz"), f("training/Utrecht/0", "wmh.nii.gz"),
               f("training/Utrecht/0/orig", "FLAIR.nii.gz"), f(f"{g1.O3}/Utrecht/0", "result.nii.gz"),
               f("additional_annotations/observer_o4/training/Utrecht/0", "result.nii.gz"), f("", "readme.pdf")]
    assert [(d, n) for d, n, _ in g1.needed(listing)] == [
        ("test/Utrecht/1/orig", "FLAIR.nii.gz"), ("test/Utrecht/1/orig", "3DT1.nii.gz"), ("test/Utrecht/1", "wmh.nii.gz"),
        ("training/Utrecht/0", "wmh.nii.gz"), (f"{g1.O3}/Utrecht/0", "result.nii.gz")]
