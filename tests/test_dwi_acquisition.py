import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pie.imaging.dwi_noise import central_patches, noise_profiles, spectral_scale
from pie.imaging.dwi_pose import estimate_pose, mean_pose, pose_span, pose_summary, second_means
from pie.imaging.dwi_schedule import compare_schedules


def poses(deg):
    return Rotation.from_euler("y", deg, degrees=True).as_matrix()


@pytest.mark.parametrize("angle", [0, 14, 15, 25])
def test_pose_threshold(angle):
    t = np.arange(200)/20
    r = poses(np.repeat([0, angle], 100))
    means = second_means(t, r, start=0., seconds=10)
    summary = pose_summary(means)
    assert summary["span"] == pytest.approx(angle, abs=1.e-5)
    assert summary["held"] == summary["peak"] == (angle >= 15)
    q = Rotation.from_euler("z", 34, degrees=True).as_matrix()
    assert pose_span(q @ means @ q.T) == pytest.approx(angle, abs=1.e-5)


def test_no_transient_hold_or_clock_repair():
    result = pose_summary(poses([0.]*6+[25.]+[0.]*6))
    assert result["peak"] and not result["held"]
    with pytest.raises(ValueError):
        mean_pose([-np.eye(3)])
    for times in [np.arange(12)/20, np.zeros(20)]:
        with pytest.raises(ValueError):
            second_means(times, poses(times), start=0., seconds=1)


def test_physical_registration():
    # Same intensities, known change in physical axes encoded in the affine.
    x, y, z = np.mgrid[-32:32, -32:32, -32:32]
    a = np.exp(-((x/17)**2+(y/22)**2+(z/14)**2))
    a += np.exp(-(((x-8)/6)**2+((y+10)/9)**2+((z-3)/9)**2))
    a += .7*np.exp(-(((x+14)/5)**2+((y-9)/5)**2+((z+7)/7)**2))
    b = np.eye(4)
    b[:3, :3] = poses(15.)
    p = estimate_pose(a, a, np.eye(4), b)
    assert p.reason is None
    assert pose_span([p.rotation, poses(-15.)]) < 1.
    from scipy.ndimage import rotate
    moved = rotate(a, 15., axes=(0, 2), reshape=False, order=3)
    same_grid = estimate_pose(a, moved, np.eye(4), np.eye(4))
    assert same_grid.reason is None
    print("angle errors", pose_span([p.rotation, poses(-15.)]),
          pose_span([same_grid.rotation, poses(15.)]))
    assert pose_span([same_grid.rotation, poses(15.)]) < 1.
    with pytest.raises(ValueError):
        estimate_pose(a, a*0., b, b)


def test_schedule():
    b = np.array([0., 700., 700., 700.])
    g = np.column_stack((np.zeros(3), np.eye(3)))
    pair = b, g
    s = compare_schedules(pair, (b, -g))
    assert s["status"] == "same" and s["reversed_at_index"] == 3
    assert compare_schedules(pair, (b, g[:, [0, 3, 1, 2]]))["status"] == "permuted"
    s = compare_schedules(pair, (np.roll(b, -1), np.roll(g, -1, axis=1)))
    assert s["status"] == "same" and not s["baselines_same"]
    assert compare_schedules(pair, (b, g[:, [0, 1, 2, 2]]))["status"] == "unmatched"
    assert compare_schedules(pair, (b*2, g))["status"] == "unmatched"
    a = b, g[:, [0, 1, 1, 2]]
    s = compare_schedules(a, (b, g[:, [0, 2, 1, 1]]))
    assert s["multiple_candidates"] and s["status"] == "permuted"
    assert compare_schedules(a, (b, g[:, [0, 1, 2, 2]]))["status"] == "unmatched"
    with pytest.raises(ValueError):
        compare_schedules(a, (b, g*2))
    with pytest.raises(ValueError):
        compare_schedules(a, a, affines=(np.eye(4), None))


def test_synthetic_noise():
    rng = np.random.default_rng(20261222)
    y = np.empty((24, 24, 18, 104))
    truth = np.linspace(1., 5., 27)
    for box, sigma in zip(central_patches(y.shape[:3]), truth, strict=True):
        y[box] = 80.+rng.normal(size=(*y[box].shape[:3], 1)) + rng.normal(0., sigma, y[box].shape)
    est = noise_profiles(y, bvals=np.r_[np.zeros(8), np.full(96, 1000.)])
    for name, vec in est.items():
        error = np.median(np.abs(vec/truth - 1))
        print(name, "median absolute relative error", error)
        assert error <= .10
    assert noise_profiles(y, bvals=np.full(104, 700.))["baseline"] is None
    assert spectral_scale(rng.normal(size=(80, 120))) == pytest.approx(1., abs=.1)
    z = rng.rayleigh(3., (24, 24, 18, 9))
    prof = noise_profiles(z, rf_off=True)["rayleigh"]
    assert prof.shape == (9, 27) and np.median(prof) == pytest.approx(3., abs=.1)
    for kwargs in [{}, {"rf_off": True, "bvals": np.ones(9)}, {"bvals": [0]}]:
        with pytest.raises(ValueError):
            noise_profiles(z, **kwargs)
    with pytest.raises(ValueError):
        noise_profiles(z*0., rf_off=True)


def test_calibrated_tracker():
    from pie.imaging.dwi_pose import tracker_rotations

    r = poses([0, 15, 23])
    quat = Rotation.from_matrix(r).as_quat()[:, [3, 0, 1, 2]]
    a, b = tracker_rotations(r*.99, -quat)
    np.testing.assert_allclose(a, r, atol=1.e-10)
    np.testing.assert_allclose(b, r, atol=1.e-10)
    for m, q in [(-r, quat), (r*.9, quat), (r @ np.diag([1., .99, 1.]), quat),
                 (r, quat*0), (r, quat[:-1])]:
        with pytest.raises(ValueError):
            tracker_rotations(m, q)


def test_global_basis_only():
    from pie.imaging.dwi_schedule import compatible_bases

    b = np.full(30, 1200.)
    g = np.random.default_rng(42).normal(size=(3, len(b)))
    g /= np.linalg.norm(g, axis=0)
    other = g[[2, 0, 1]]*np.array([[1], [-1], [1]])
    pairs = compatible_bases((b, g), (b, other))
    assert len(pairs) == 1 and pairs[0]["maximum"] < 1.e-5
    assert not compatible_bases((b, g), (b, np.roll(other, 1, axis=1)))
    assert not compatible_bases((b, g), (b+100, other))
    assert len(compatible_bases((b[:3], np.eye(3)), (b[:3], np.eye(3)))) == 4


def test_quantized_reference_moment():
    z = np.zeros((24, 24, 18, 5))
    z[::2] = 6.
    scale = noise_profiles(z, rf_off=True, reference="moment")["rayleigh"]
    np.testing.assert_allclose(scale, 3.)
    y = np.random.default_rng(20261222).rayleigh(8., (24, 24, 18, 12))
    scale = noise_profiles(y, rf_off=True, reference="moment")["rayleigh"]
    assert np.median(abs(scale/8.-1.)) < .05
    with pytest.raises(ValueError):
        noise_profiles(z, bvals=np.zeros(5), reference="moment")
    with pytest.raises(ValueError):
        noise_profiles(z, rf_off=True, reference="unrecognized")
