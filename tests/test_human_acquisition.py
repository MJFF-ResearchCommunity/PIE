from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def test_tracker_match_and_disagreement(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from validate_optical_pose import clock, reduce_window

    times = np.arange(0., 42., .05)
    m = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
    r = Rotation.from_euler("x", np.where(times < 20., 0., 20.), degrees=True)
    m[:, :3, :3] = .99*r.as_matrix()
    q = r.as_quat()[:, [3, 0, 1, 2]]
    assert reduce_window([(times, m)], 42, 0)["reason"] == "Expected proper rotations"
    assert reduce_window([(times, m, q)], 42, 5)["held"]
    assert reduce_window([(times, m, q[:-1])], 42, 0)["reason"] == "different frame IDs"
    bad = np.tile([1., 0., 0., 0.], (len(q), 1))
    assert reduce_window([(times, m, bad)], 42, 0)["reason"] == "span disagreement"
    assert reduce_window([], 42, 0)["reason"]
    assert clock("11:42:05.007") == clock("114205.007")
    with pytest.raises(ValueError):
        clock("126001")


def test_profile_gates(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from validate_massive_acquisition import compare_noise

    ref = np.tile(np.arange(1., 28.), (72, 1))
    row = dict(spectral=ref[0], baseline=ref[0]*1.5)
    assert not compare_noise(ref, [row]*59)["spectral"]["passed"]
    out = compare_noise(ref, [row]*60)
    assert out["spectral"]["passed"] and not out["baseline"]["passed"]
    ref[1::2] = ref[1::2, ::-1]
    out = compare_noise(ref, [row]*72)
    assert not out["reference"]["passed"] and not out["spectral"]["passed"]
