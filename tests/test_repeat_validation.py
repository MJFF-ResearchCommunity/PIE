"""Negative and positive controls for new research-only methods."""
import numpy as np
import pandas as pd
import pytest

from pie.imaging.motion_artifacts import ARTIFACT_FEATURES
from pie.imaging.paired_motion import fit_paired_artifact_review
from pie.imaging.nm_repeat_qc import match_dopamine_scan, round_trip
from pie.imaging.repeat_diffusion import paired_error, repeat_gradients


def test_paired_model_invariance_and_disjointness():
    rng = np.random.default_rng(11)
    a = rng.normal(size=(20, len(ARTIFACT_FEATURES)))
    values = pd.DataFrame(np.vstack([a, a + 1.]), columns=ARTIFACT_FEATURES)
    ids = [str(i) for i in range(20)] * 2
    roles = np.repeat([0, 1], 20)
    model = fit_paired_artifact_review(values, ids, roles, protocol="T2")
    other = fit_paired_artifact_review(values.iloc[::-1], ids[::-1], roles[::-1], protocol="T2")
    x = values.iloc[[0, 20]]
    scores = model.score(x, ["new"] * 2, protocol="T2")
    assert scores[0] < scores[1]
    assert np.allclose(other.score(x, ["new"] * 2, protocol="T2"), scores)
    with pytest.raises(ValueError):
        model.score(x, ["1"] * 2, protocol="T2")
    with pytest.raises(ValueError):
        model.score(x, ["new"] * 2, protocol="T1")
    with pytest.raises(ValueError):
        fit_paired_artifact_review(values, ids, np.zeros(40), protocol="T2")
    with pytest.raises(ValueError):
        fit_paired_artifact_review(values * 0., ids, roles, protocol="T2")


def test_nominal_is_opt_in_and_does_not_mutate_vectors():
    b = np.array([5, 0, 1000])
    v = np.eye(3)
    with pytest.raises(ValueError):
        repeat_gradients((1, 1, 1, 3), b, v)
    b2, v2, n = repeat_gradients((1, 1, 1, 3), b, v, nominal=True)
    assert n == 2 and not b2[:2].any() and not v2[:, :2].any()
    assert np.array_equal(v, np.eye(3)) and b[0] == 5
    assert np.array_equal(v[:, 2], v2[:, 2])


@pytest.mark.parametrize("b,v", [(6, 1), (25, 1), (5, np.nan), (0, .5), (-5, 1), (np.nan, 1)])
def test_no_silent_repair(b, v):
    vectors = np.eye(3)
    vectors[0, 0] = v
    with pytest.raises(ValueError):
        repeat_gradients((2, 3, 2, 3), [b, 0, 1000], vectors, nominal=True)


def test_differences_are_symmetric_and_fail_incomplete_panel():
    pairs = [[.001, .00101], [.002, .00202], [None, .003]]
    result = paired_error(pairs, scale="relative", limits=(5, 10))
    assert result["complete"] == 2 and not result["passed"]
    assert result["median"] == pytest.approx(1 / 1.005)
    rev = paired_error([p[::-1] for p in pairs], scale="relative", limits=(5, 10))
    assert result["bias"] == -rev["bias"]
    assert result["ci"] == rev["ci"]
    assert paired_error(pairs[:2], scale="relative", limits=(5, 10))["passed"]
    assert paired_error([[.1, .2], [.3, .4]], scale="points", limits=(3, 5))["median"] == pytest.approx(10)
    assert not paired_error([[0, 0], [1, 1]], scale="relative", limits=(5, 10))["passed"]


def test_physical_space_inverse_is_insufficient_without_coverage():
    sitk = pytest.importorskip("SimpleITK")
    img = sitk.Image([11, 11, 11], sitk.sitkFloat32)
    img.SetSpacing((.5, .5, 3.))
    tx = sitk.TranslationTransform(3, (9., 0., 0.))
    identity = sitk.TranslationTransform(3)
    assert round_trip(img, img, identity, identity) == (0, 27)
    assert round_trip(img, img, tx, tx.GetInverse()) == (0, 0)
    assert round_trip(img, img, tx, identity) == (9., 0)


META = dict(development=False, gre_mt=True, native=True, siemens=True, full_slab=True,
            slab_mm=24, nm_qc=True, laterality=True, independent=True)
SPECT = dict(tracer="ioflupane", modality="SPECT", region="postcommissural_putamen",
             reference="cerebral_white_matter", laterality=True, bilateral=True,
             qc=True, offset_days=180, scan="one")


def test_matching_ignores_measurements_and_breaks_temporal_ties():
    assert match_dopamine_scan([SPECT], **META) == "one"
    earlier = dict(SPECT, offset_days=-180, scan="two")
    assert match_dopamine_scan([SPECT, earlier], **META) == "two"
    assert match_dopamine_scan([SPECT, SPECT], **META) is None
    assert match_dopamine_scan([SPECT, dict(SPECT, scan="other")], **META) is None


@pytest.mark.parametrize("field,value", [("modality", "PET"), ("tracer", "different"), ("laterality", None),
                                          ("bilateral", False), ("qc", False), ("offset_days", 181),
                                          ("offset_days", -181), ("offset_days", 0.5), ("reference", "other")])
def test_ineligible_dopamine_scan(field, value):
    assert match_dopamine_scan([{**SPECT, field: value}], **META) is None


@pytest.mark.parametrize("field,value", [("siemens", False), ("slab_mm", 23.9), ("independent", None),
                                          ("laterality", False), ("development", True), ("gre_mt", False)])
def test_ineligible_nm_scan(field, value):
    assert match_dopamine_scan([SPECT], **{**META, field: value}) is None
