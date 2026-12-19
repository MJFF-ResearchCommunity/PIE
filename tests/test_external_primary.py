"""The input arrays in this file are entirely artificial."""
from pathlib import Path
import json
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import external_flair_primary as primary
import external_travellers as travel


def fictional_panel(sites=("cfmri", "sdsu")):
    rng = np.random.default_rng(33)
    bias = np.linspace(.94, 1.06, len(sites))
    out = []
    for p in range(9):
        trait = rng.lognormal(8, .3, len(travel.FEATURES))
        for i, s in enumerate(sites):
            v = trait * bias[i] * rng.lognormal(0, .006, len(trait))
            out.append(dict(sub=str(p), age=20+3*p, sex=p % 2, eTIV=rng.normal(1.5e6, 1e5), qc_pass=1,
                            scanner=s, **dict(zip(travel.FEATURES, v))))
    return pd.DataFrame(out)


def test_swap_refits():
    d = fictional_panel()
    r = travel.sdsu(d)
    assert r["permutations"] == 512 and r["tail"] == 2 and r["retained"] == 15
    null = travel.permutations(d)
    for i in [1, 76, 276, 511]:
        mask = np.repeat([k == "1" for k in f"{i:09b}"], 2)
        flip = d.copy()
        flip.loc[mask, "scanner"] = flip.loc[mask, "scanner"].map({"cfmri":"sdsu","sdsu":"cfmri"})
        assert travel.crossfit(flip, combat=False)["median_offset_over_raw"] == pytest.approx(null[i])


def test_missing_panels_and_etiv():
    d = fictional_panel()
    d.loc[2, "eTIV"] = np.nan
    r = travel.sdsu(d)
    assert r["screen_pass"] is None and "median_offset_over_combat" not in r
    with pytest.raises(ValueError):
        travel.sdsu(d.iloc[1:])
    with pytest.raises(ValueError):
        travel.srpbs(d, b=3)


def test_cluster_resampling(monkeypatch):
    d = fictional_panel(["A","B","C"])
    # Trait marker retained across copies. No held-out copies used for calibration.
    original = travel.offsets
    def checked(tr, te, keys):
        assert set(tr.age).isdisjoint(te.age)
        return original(tr, te, keys)
    monkeypatch.setattr(travel, "offsets", checked)
    x = travel.srpbs(d, b=7)
    assert x["estimable"] > 0 and x["passes_numeric_criteria"] is False
    with pytest.raises(ValueError):
        travel.crossfit(d, weights=[8,1,0,0,0,0,0,0,0])


def test_label_guards_and_fp():
    a = np.zeros((4,4,4))
    b = a.copy()
    b[2,2,2] = 1
    case = primary.scored_case(a, a, b, 3)
    assert case["added_fp_ml"] == pytest.approx(.003)
    assert np.isnan(case["candidate_dice"])
    for args in [(2*b,a,b), (a,b,a), (a,None,a), (a,a,b[1:])]:
        with pytest.raises(ValueError):
            primary.scored_case(*args, 3)
    with pytest.raises(ValueError):
        primary.summarise(pd.DataFrame([case]))


def cases():
    for i in range(49):
        ref = np.zeros((5,5,5), np.uint8)
        ref.ravel()[:i+1] = 1
        seed = ref.copy()
        seed.ravel()[i//3:] = 0
        yield i, "GE" if i < 23 else "Siemens", ref, seed


def test_technical_failure():
    d = []
    for i, v, ref, seed in cases():
        r = primary.scored_case(ref, seed if i else None, ref if i else None, 3)
        d.append(dict(case=str(i), vendor=v, **r))
    assert d[0]["candidate_dice"] == 0
    result = primary.summarise(pd.DataFrame(d), b=100)
    assert result["overall"]["success"] == 48
    assert result["overall"]["candidate"]["icc_zero_if_failure"] < 1
    assert not result["passes_numeric_criteria"]


def test_manifest_and_predictions(tmp_path):
    m = dict(release="10.5281/zenodo.18339994", provenance_record="artificial",
             independent_of_pie=True, independent_of_training=True, manual_reference_verified=True,
             published_split_verified=True, native_inputs_verified=True, cases=[])
    pred = dict(architecture="x86_64", predictions={})
    def save(folder, name, array):
        folder.mkdir(exist_ok=True, parents=True)
        img = nib.Nifti1Image(array, np.eye(4))
        img.header.set_xyzt_units("mm")
        f = folder / (name + ".nii.gz")
        nib.save(img, f)
        return primary.digest(f)
    for i, v, ref, seed in cases():
        sid = str(i)
        raw = ref + 3
        p = tmp_path / "masks" / sid
        pred["predictions"][sid] = {"seed": save(p, "seed", seed), "candidate": save(p, "candidate", ref)}
        m["cases"].append(dict(case=sid, vendor=v, split="test",
                               t1_sha256=save(tmp_path/"scans", sid + "_T1w", raw + 1),
                               flair_sha256=save(tmp_path/"scans", sid + "_FLAIR", raw),
                               label_sha256=save(tmp_path/"labels", sid, ref)))
    f = tmp_path / "manifest.json"
    f.write_text(json.dumps(m))
    lock = primary.digest(f)
    d = primary.verify_manifest(f, lock)
    pred["manifest"] = lock
    pt = tmp_path / "predictions.json"
    pt.write_text(json.dumps(pred))
    res = primary.score(tmp_path, d, lock, tmp_path/"labels", primary.digest(pt))
    assert res["passes_numeric_criteria"]
    assert res["overall"]["candidate"]["icc"] == pytest.approx(1)
    json.dumps(primary.cleaned(res), allow_nan=False)
    with pytest.raises(ValueError):
        primary.score(tmp_path, d, lock, tmp_path/"labels", "wrong")
    m["independent_of_training"] = False
    f.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        primary.verify_manifest(f, primary.digest(f))
