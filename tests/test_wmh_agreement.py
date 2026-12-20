import nibabel as nib
import numpy as np
import pytest

from pie.imaging.wmh_agreement import paired_wmh_audit, edinburgh_screen
from pie.stats.agreement import icc21


def image(n):
    a = np.zeros((8, 8, 8), np.uint8)
    a.flat[:n] = 1
    result = nib.Nifti1Image(a, np.diag([1, 2, 3, 1]))
    result.header.set_xyzt_units("mm")
    return result


def test_paired_screen_including_empty_reference():
    cases = {str(n): (image(n), image(1), image(n)) for n in range(20)}
    report = paired_wmh_audit(cases, expected=cases)
    assert report["positive"] == 19 and report["revision"]["mean_empty_fp_ml"] == 0.
    assert report["seed"]["mean_empty_fp_ml"] == pytest.approx(.006)
    assert report["dice"]["revision"]["point"] == 1.
    assert report["icc"]["revision"]["point"] == pytest.approx(1.)
    assert report["icc"]["seed"]["point"] == pytest.approx(icc21(np.c_[np.arange(20), np.ones(20)]))
    assert edinburgh_screen(report)
    cases["5"] = (image(5), image(1), None)
    report = paired_wmh_audit(cases, expected=cases)
    assert report["revision"]["failed"] == 1 and report["dice"]["revision"]["point"] == pytest.approx(18/19)
    assert not edinburgh_screen(report)


def test_undefined_and_invalid_data():
    cases = {str(n): (image(0), image(0), image(0)) for n in range(20)}
    report = paired_wmh_audit(cases, expected=cases)
    assert report["icc"]["revision"]["ci95"] is None
    assert report["dice"]["revision"]["point"] is None and not edinburgh_screen(report)
    with pytest.raises(ValueError):
        paired_wmh_audit(cases, expected=list(cases) + ["missing"])
    invalid = image(1)
    invalid.affine[1, 3] += 1
    cases["0"] = (image(1), image(1), invalid)
    with pytest.raises(ValueError, match="grid"):
        paired_wmh_audit(cases, expected=cases)
    invalid = image(1)
    invalid.dataobj[0, 0, 0] = 2
    cases["0"] = (invalid, image(1), image(2))
    with pytest.raises(ValueError, match="binary"):
        paired_wmh_audit(cases, expected=cases)
