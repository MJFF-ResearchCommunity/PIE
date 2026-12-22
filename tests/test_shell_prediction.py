"""Out-of-shell loss comparisons under known angular gains."""
import numpy as np
import pytest

from pie.imaging import regional_phantom as ph
from pie.imaging.shell_prediction import ShellPrediction, predict_low_shell, summarize_predictions
from validate_shell_prediction import run


def test_low_shell_preference_uses_distinct_directions_and_clamps():
    b, g = ph.encoding()
    g[:, -32:] = ph.anatomy(776).rotation @ g[:, -32:]
    planes = np.repeat(np.arange(4), 12)
    mass = np.ones(len(planes))
    x = np.outer(np.tile([-1., 1.], 24), g[0]**2)
    y = np.exp(.0003*b*x)
    first = predict_low_shell(y, b, g, planes, mass)
    assert first.preferred and first.advantage > 0 and first.clipped == 0
    y[:, b == 500] = np.exp(.45*x[:, b == 500])
    second = predict_low_shell(y, b, g, planes, mass)
    assert not second.preferred and second.advantage < 0
    y[0, 12] = 0.
    assert predict_low_shell(y, b, g, planes, mass).clipped == 1
    with pytest.raises(ValueError, match="two nominal"):
        predict_low_shell(y, np.minimum(b, 500.), g, planes, mass)


def test_plane_gains_and_equal_loss_do_not_qualify():
    b, g = ph.encoding()
    planes = np.repeat(np.arange(5), 8)
    y = np.exp(np.outer(planes, b*g[0]**2)/10000)
    result = predict_low_shell(y, b, g, planes, np.ones(len(planes)))
    assert not result.preferred
    tie = ShellPrediction(1., 1., 1., 0, 20)
    assert not tie.preferred and tie.advantage == 0


def test_no_contrast_is_counted_and_registration_is_checked(tmp_path):
    blank = dict(evidence=True, unchanged=0., scaled=0., zero=0., clipped=0, samples=700)
    stats = summarize_predictions([[blank, blank]], 2)
    assert stats["total"] == stats["missing"] == stats["evidence"] == 2
    assert stats["accepted"] == stats["advantage"]["n"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_predictions([[blank]], 2)
    (tmp_path / "shells.md").write_text("changed")
    with pytest.raises(ValueError, match="registration"):
        run(tmp_path, simulation=True)
