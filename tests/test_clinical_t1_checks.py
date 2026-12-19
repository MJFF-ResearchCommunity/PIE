"""Independent synthetic checks of the clinical T1 studies' calculation and lock rules.

These tests supplement the original frozen tests. No measured value from
either evaluation cohort is used as a fixture or an acceptance threshold.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from pie.imaging.clinical_t1 import paired_transfer_summary
from pie.imaging.intracranial import icv_agreement


def test_auroc_resamples_whole_pairs_with_ties():
    # Deliberate cross-person ties and non-monotone person ordering.
    values = np.array([[1., 1.], [2., 3.], [4., 3.], [1., 5.], [2., 4.], [1., 2.]])
    n = len(values)
    rows = pd.DataFrame({"sub": np.repeat(np.arange(n), 2),
                         "motion": np.tile([0, 1], n), "audit_score": values.ravel(),
                         "audit_flag": (values.ravel() >= 3).astype(int)})
    report = paired_transfer_summary(rows.sample(frac=1, random_state=2), expected=n, seed=10)
    idx = np.random.default_rng(10).choice(n, size=(10000, n))
    ranks = rankdata(values[idx].reshape(len(idx), 2*n), axis=1)
    area = (ranks[:, 1::2].sum(axis=1) - n*(n+1)/2) / (n*n)
    np.testing.assert_allclose(report["auc_ci95"], np.percentile(area, [2.5, 97.5]))
    assert report["ties"] == 1 and report["higher"]["success"] == 4
    assert report["sign_p"] == pytest.approx(6/32)
    assert report["sensitivity"]["success"] == 4
    assert report["specificity"]["success"] == 5


def test_missing_acquisition_preserves_denominator():
    rows = pd.DataFrame({"sub": ["A", "A", "B", "B"], "motion": [0, 1, 0, 1],
                         "audit_score": [0., np.nan, np.nan, 1.],
                         "audit_flag": [0., np.nan, np.nan, 1.]})
    report = paired_transfer_summary(rows, expected=2)
    assert report["missing_scans"] == report["expected_pairs"] == 2
    assert report["complete_pairs"] == 0 and "auc" not in report
    assert not report["ordering_pass"] and not report["cutoff_pass"]
    rows.loc[1, "audit_flag"] = 1.
    with pytest.raises(ValueError, match="invalid predictions"):
        paired_transfer_summary(rows, expected=2)


def test_concordance_against_population_covariance_and_zero_variance():
    manual = np.array([1000., 1250., 1500., 1750.]) * 1000
    predicted = manual + np.array([-5., 1., 15., 35.]) * 1000
    result = icv_agreement(predicted, manual)
    cov = np.cov(manual, predicted, ddof=0)
    expected = 2 * cov[1, 0] / (np.trace(cov) + (manual.mean() - predicted.mean())**2)
    assert result["ccc"] == pytest.approx(expected)
    assert result["mean_error_ml"] == pytest.approx(11.5)
    # Perfect agreement with no variation leaves concordance undefined.
    flat = icv_agreement([100., 100.], [100., 100.])
    assert flat["ccc"] is flat["ccc_ci95"] is flat["pearson_r"] is None
    assert flat["ccc_estimable"] == 0 and flat["mdape"] == 0.


@pytest.mark.parametrize("study", ["clinical_t1", "manual_icv"])
def test_prediction_lock_checked_before_scoring(study, tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = spec_from_file_location("locked_study", scripts / f"validate_{study}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if study == "clinical_t1":
        (tmp_path / "T1w-locked.csv").write_bytes(b"changed")
        with pytest.raises(ValueError, match="frozen predictions"):
            module.score(tmp_path, "T1w", "0" * 64)
    else:
        (tmp_path / "training-icv.json").write_bytes(b"changed")
        with pytest.raises(ValueError, match="Unfrozen predictions"):
            module.score(tmp_path, {"training": "0" * 64})
