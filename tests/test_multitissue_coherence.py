"""Moment preservation and record accounting for the angular shuffle check."""
import numpy as np
import pytest

from pie.imaging.multitissue_coherence import angular_control, coherence_summary, permuted_blocks


def test_shuffled_shells_preserve_rows_and_destroy_collinearity():
    shell = np.tile(np.arange(12), (60, 1))
    blocks = [shell, shell+100.]
    shuffled = permuted_blocks(blocks, np.random.default_rng(451))
    for i in range(2):
        part = shuffled[:, i*12:i*12+12]
        np.testing.assert_array_equal(np.sort(part, axis=1), blocks[i])
        assert not np.array_equal(part[0], part[1])
    y = np.column_stack([np.ones(60), shell*.1, shell*.2])
    y[30:, 1:] *= -1
    b = np.repeat([0., 500., 1500.], [1, 12, 12])
    result = angular_control(y, b, np.ones(len(y)), noise_sd=.5, seed=71)
    assert result["above"] and result["observed"] > result["median"]
    assert result == angular_control(y, b, np.ones(len(y)), noise_sd=.5, seed=71)
    with pytest.raises(ValueError):
        angular_control(y, b, np.ones(len(y)), noise_sd=.5, seed=71, draws=0)


def test_shuffle_uses_people_as_units():
    def visit(active):
        return [dict(active=active, observed=2., median=1., draws=99, above=True)]*4

    visits = [visit(0), visit(99), visit(0), visit(0), visit(99), visit(99)]
    report = coherence_summary(visits, 3)
    assert report["person_percent"]["n"] == 3
    assert report["person_percent"]["median"] == 50.
    assert report["draws"] == 3*8*99 and report["above"] == 24
    with pytest.raises(ValueError):
        coherence_summary(visits[1:], 3)
    with pytest.raises(ValueError):
        coherence_summary([visit(100)]*6, 3)
