"""Synthetic-only regression checks for the exploratory follow-up."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import imaging_wmh_boundary as wm


def test_native_growth():
    flair = np.random.default_rng(1).normal(80, 1, (33, 33, 7))
    seed = np.zeros_like(flair, bool)
    seed[16, 16, 3] = True
    flair[16:22, 16, 3] = 140
    flair[16, 16, 4] = 140
    flair[13, 16, 3] = 140
    result, envelope = wm.grow(flair, seed, [1, 1, 4])
    assert result[16:20, 16, 3].all()
    assert not result[20, 16, 3] and not envelope[16, 16, 4]
    assert not result[13, 16, 3]  # disconnected
    assert not wm.grow(flair, ~np.ones_like(seed), [1, 1, 4])[0].any()
    with pytest.raises(ValueError):
        wm.grow(flair, seed, [0, 1, 1])


def test_identical_pairs():
    f = pd.DataFrame(dict(scanner=list("aaaabbbb"), vol_ref_mm3=range(8), vol_pred_mm3=np.arange(8)+2, dice=0.7))
    assert all(d["ci95"] == [0., 0.] for d in wm.paired(f, f, 100).values())
    with pytest.raises(ValueError):
        wm.paired(f, f.iloc[::-1])


import imaging_paired_followup as follow


def test_hemisphere_and_matching():
    d = pd.DataFrame({"patno": [1, 2, 3], "acquisition_date": ["2025-01-16"]*3})
    dat = pd.DataFrame({"PATNO": [1, 1, 2, 2, 3], "DATSCAN_DATE": pd.to_datetime(
        ["2025-01-01", "2025-01-31", "2025-01-01", "2025-01-01", "2023-03-01"]),
        follow.DAT[0]: 1., follow.DAT[1]: 2.})
    z, flow = follow.nm_pairs(d, dat)
    assert z.days.tolist() == [-15] and flow["ambiguous"] == flow["no_match_by_180d"] == 1
    sample = pd.DataFrame(np.random.default_rng(3).normal(size=(80, 2)), columns=follow.NM)
    sample[follow.DAT] = sample[follow.NM].to_numpy()
    sample["days"] = sample["gap"] = 0
    assert follow.nm_stats(sample, 50)["advance"]
    sample[follow.DAT] = sample[follow.NM[::-1]].to_numpy()
    assert follow.nm_stats(sample, 50)["asymmetry"]["estimate"] == pytest.approx(-1)


def test_t1_label_exchange():
    s, _, _ = follow.cp.synthetic()
    s[follow.CP] = 0.0
    z = follow.followup(s, 50)
    assert z["noise"]["paired_ratio"]["ci95"] == pytest.approx([1, 1])
    rng = np.random.default_rng(4)
    label = rng.uniform(50, 900, (len(s), 2))
    s[follow.CP] = label
    s[follow.LV] = s[follow.LV] - label
    assert follow.followup(s, 50)["noise"]["paired_ratio"]["ci95"][1] < 1
    s.loc[0, follow.CP[0]] = np.nan
    with pytest.raises(ValueError):
        follow.compartments(s)


def test_repeats_clustered_by_person():
    f = pd.DataFrame({"sub": [1, 1, 1, 1, 2, 2], "scanner": list("aabbaa")})
    for k in follow.LV:
        f[k] = [100, 104, 200, 198, 600, 601]
    f[follow.CP] = 0
    out = follow.repeatability(follow.compartments(f), 50)
    assert (out["n"], out["df"], out["repeat_groups"]) == (2, 3, 3)
    assert out["paired_ratio"]["estimate"] == 1


def test_auc_paired_ties_strata_and_missing():
    import analyse_dwi_fw as fw
    d, _ = fw.synthetic()
    d["fw_method"] = "multishell_nls"
    d["putamen_l_fw"] = d["putamen_r_fw"] = d[fw.VALUE]
    z = follow.diffusion_stats(d, 50)
    assert z["auc"]["difference"]["ci95"] == [0., 0.]
    d["putamen_l_fw"] = d["putamen_r_fw"] = 0.3
    d.loc[0, "putamen_l_fw"] = np.nan
    z = follow.diffusion_stats(d, 50)
    assert z["flow"]["missing_or_ineligible_putamen"] == 1
    assert z["auc"]["putamen"]["estimate"] == 0.5
    d["putamen_l_fw"] = d["putamen_r_fw"] = d.dat_d_nsdiss
    assert follow.diffusion_stats(d, 100)["advance"]


def test_single_shell_ambiguity():
    a, b = follow.single_shell_example()
    assert a["signal"][:2] == pytest.approx(b["signal"][:2])
    assert abs(a["signal"][2] - b["signal"][2]) > 0.01


def test_apply_blind_native_mask(tmp_path, monkeypatch):
    import apply_wmh_boundary as tool
    import nibabel as nib
    from pie.imaging import flair

    aff = np.diag([-1., 1., 3., 1.])
    arr = np.random.default_rng(14).normal(80, 1, (33, 33, 7)).astype(np.float32)
    arr[14:17, 16, 3] = 150.
    binary = np.zeros(arr.shape, np.uint8)
    binary[14, 16, 3] = 1
    img = nib.Nifti1Image(arr, aff)
    img.header.set_xyzt_units("mm")
    seed = nib.as_closest_canonical(nib.Nifti1Image(binary, aff))
    path = tmp_path / "raw.nii.gz"
    nif = tmp_path / "seed.nii.gz"
    nib.save(img, path)
    nib.save(seed, nif)
    summary = tool.apply(path, tmp_path / "result", seed=nif)
    assert summary["candidate_ml"] > summary["seed_ml"]
    with pytest.raises(FileExistsError):
        tool.apply(path, tmp_path / "result", seed=nif)
    wrong = aff.copy()
    wrong[1, 3] = 1.
    with pytest.raises(RuntimeError):
        tool.native_seed(img, nib.Nifti1Image(binary, wrong))

    def mock_truenet(source, t1, work, **kw):
        work.mkdir()
        nib.save(nib.as_closest_canonical(img), work / "FLAIR.nii.gz")
        return seed

    monkeypatch.setattr(flair, "run_truenet", mock_truenet)
    (tmp_path / "mri").mkdir()
    nib.save(nib.MGHImage(arr, aff), tmp_path / "mri" / "orig.mgz")
    second = tool.apply(path, tmp_path / "model", fastsurfer=tmp_path)
    assert second["candidate_ml"] == summary["candidate_ml"]
    pred = nib.load(tmp_path / "model" / "candidate.nii.gz")
    assert np.allclose(pred.affine, aff)
    assert np.array_equal(pred.get_fdata(), wm.grow(arr, binary, [1, 1, 3])[0])


def test_traveller_blind_correction():
    import imaging_scanner_followup as scan
    f = pd.DataFrame({"sub": [1, 1, 2, 2, 3, 3], "scanner": list("ababab"), "value": [1., 4., 2., 8., 3., 12.]})
    assert scan.offsets(f[:4], f[4:], ["value"]).value.tolist() == pytest.approx([6., 6.])
    assert scan.offsets(f[:4], f[4:5], ["value"]).value.iloc[0] == pytest.approx(6.)
    with pytest.raises(ValueError):
        scan.offsets(f, f[4:], ["value"])
    with pytest.raises(ValueError):
        scan.offsets(f[1:4], f[4:], ["value"])


def test_traveller_synthetic():
    import imaging_scanner_followup as scan
    d, _ = scan.study.synthetic(scanner_sd=6.)
    z = scan.evaluate(d, b=40)
    assert z["comparisons"]["paired_over_raw"]["median"] < 1.
