"""Synthetic resting derivatives. No clinical inputs or participant identifiers."""
import numpy as np
import pandas as pd
import pytest

from pie.imaging.rest_audit import check_parcels, paired_patterns, precision_profile, t1_availability


def sample(tmp_path, legacy=True):
    x = pd.DataFrame(np.random.default_rng(17).normal(size=(25, 4)), columns=list("abcd"))
    x["d"] = np.nan
    r = x.corr().loc[list("cadb"), list("dbac")]
    meta = pd.DataFrame({"index": [1, 2, 3, 4], "label" if legacy else "name": list("abcd"),
                         "network_label": ["A", "A", "B", None]})
    ts, mat, atlas = [tmp_path / (name + ".tsv") for name in ("signal", "ref", "atlas")]
    x.to_csv(ts, sep="\t", index=False)
    r.to_csv(mat, sep="\t", index_label="Node")
    meta.to_csv(atlas, sep="\t", index=False)
    return ts, mat, atlas


@pytest.mark.parametrize("legacy", [True, False])
def test_labels_and_missing_parcels(tmp_path, legacy):
    paths = sample(tmp_path, legacy)
    check, z, means = check_parcels(*paths)
    assert check["passed"] and check["compared"] == 3
    assert len(z) == 6 and np.isnan(z).sum() == 3
    assert means["A__B"] == pytest.approx(np.mean([z[1], z[3]]))
    assert precision_profile(*paths[:2])["outside"] == 0


@pytest.mark.parametrize("problem", ["partial", "constant", "duplicate", "asymmetric", "different", "mask"])
def test_bad_derivatives(tmp_path, problem):
    ts, mat, atlas = sample(tmp_path)
    x = pd.read_table(ts)
    r = pd.read_table(mat, index_col="Node")
    if problem == "partial":
        x.iloc[2, 0] = np.nan
    elif problem == "constant":
        x["a"] = 1
    elif problem == "duplicate":
        x.columns = list("aabd")
    elif problem == "asymmetric":
        r.loc["a", "b"] += .1
    elif problem == "different":
        r.loc["a", "b"] = r.loc["b", "a"] = .5
    else:
        r.loc["a", "b"] = r.loc["b", "a"] = np.nan
    x.to_csv(ts, sep="\t", index=False)
    r.to_csv(mat, sep="\t", index_label="Node")
    if problem in {"different", "mask"}:
        assert not check_parcels(ts, mat, atlas)[0]["passed"]
    else:
        with pytest.raises(ValueError):
            check_parcels(ts, mat, atlas)


def test_pattern_ties_do_not_count_as_matches():
    a = np.array([[1., 2, 5], [5., 4, 2], [1., 2, 5]])
    assert paired_patterns(a, a)["hits"] == [1, 1]
    with pytest.raises(ValueError):
        paired_patterns(a, a[:2])


def test_date_and_person_must_match_and_do_not_double_count():
    draw = pd.DataFrame(dict(patno=[1, 2, 3], date=["2021-01-01"] * 3, stratum="rest"))
    s = pd.DataFrame(dict(patno=[1, 3], session_date=["2021-01-01", "2021-01-02"]))
    archive = draw.assign(desc=["T1", "T1", "T1 FLAIR"])
    result, more = t1_availability(draw, s, archive, pattern="T1")
    assert result["rest"] == dict(sessions=1, archive=1, missing=1)
    assert list(more.patno) == [3]
    with pytest.raises(ValueError):
        t1_availability(pd.concat([draw, draw]), s, archive, pattern="T1")
