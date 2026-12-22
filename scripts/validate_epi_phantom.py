"""Known-pose, invertible static-EPI phantom. Reference generator uses no interpolation."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from scipy.spatial.transform import Rotation

from collect_icv_repeats import seal
from pie.imaging.epi_motion import StaticField, correct_static_series

POSES = (
    ((1., 0., -2.), (2., -1., .5)), ((-2., 1., 1.), (-1., .5, 1.)),
    ((0., -1.5, 1.5), (1., -2., -1.)), ((1., 2., .5), (1.5, .5, -2.)),
    ((-1., 1., -2.), (1., 1., 1.)), ((2., -2., 1.), (-2., -1., 1.5)),
)


def texture(world):
    x, y, z = world.T
    radius = (x/53)**2 + (y/60)**2 + (z/45)**2
    brain = .5 * (1. - np.tanh(16. * (radius - 1.)))
    return brain * (1. + .16*np.sin(.19*x+.12*y) + .2*np.cos(.18*y-.15*z)
                    + .12*np.sin(.21*z+.08*x) + .08*np.cos(.3*x-.2*y+.23*z))


def challenge():
    shape = (72, 74, 60)
    mid = (np.array(shape)-1)/2
    affine = np.eye(4)
    affine[:3, :3] = Rotation.from_euler("xyz", [6, 0, -9], degrees=True).as_matrix() * 2
    affine[:3, 3] = -affine[:3, :3] @ mid
    index = np.indices(shape).reshape(3, -1).T.astype(float)
    world = apply_affine(affine, index)
    offset = 1.2 + .6*np.sin(index[:, 0]/9)*np.cos(index[:, 2]/7)
    slope = .022
    shifts = offset + slope * (index[:, 1] - mid[1])
    acquired = index.copy()
    acquired[:, 1] = mid[1] + (index[:, 1] - mid[1] - offset)/(1. + slope)
    undistorted = apply_affine(affine, acquired)
    baseline = texture(world).reshape(shape)
    region = baseline > .4
    ideal = [np.eye(4)]
    for angles, shift in POSES:
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        pose[:3, 3] = shift
        ideal.append(pose)
    frames = [texture(apply_affine(np.linalg.inv(t), undistorted)).reshape(shape)/(1.+slope)
              for t in ideal]
    data = np.stack(frames, axis=3).astype(np.float32)
    meta = dict(PhaseEncodingDirection="j", TotalReadoutTime=.08)
    field = StaticField.from_hz(shifts.reshape(shape)/.08, affine, meta)
    # Identical texture across volumes isolates the geometry and gradient indexing.
    b = np.array([0, 700, 1200, 700, 1200, 700, 0])
    v = np.zeros((3, len(b)))
    v[:, 1:6] = np.eye(3)[:, [0, 1, 2, 1, 0]]
    check = texture(apply_affine(np.linalg.inv(ideal[-1]), world)).reshape(shape)
    result = correct_static_series(nib.Nifti1Image(data, affine), b, v, field,
                                    raw_is_uncorrected=True, last_b0_check=check, mask=region)
    landmarks = world[region.ravel()][::97]
    basis = affine[:3, :3] @ np.diag([-.5, .5, .5])
    delta, rms, gradient = [], [], []
    for i, truth in enumerate(ideal[1:], 1):
        estimate = result["poses"][i]
        error = apply_affine(estimate, landmarks) - apply_affine(truth, landmarks)
        delta.append(float(np.median(np.linalg.norm(error, axis=1))))
        oracle, valid = field.sample(data[..., i], fixed_to_moving=truth)
        if not valid[region].all() or not result["composed_support"][region].all():
            raise ValueError("Phantom lost known anatomy")
        versions = [data[..., i], result["field"][..., i], result["composed"][..., i], oracle]
        rms.append([float(np.sqrt(np.mean((x[region]-baseline[region])**2))) for x in versions])
        expected = basis.T @ estimate[:3, :3].T @ basis @ v[:, i]
        gradient.append(float(np.linalg.norm(result["rotated"][:, i] - expected)))
    zero = StaticField.from_hz(np.zeros(shape), affine, meta)
    identity, support = zero.sample(data[..., 0], fixed_to_moving=np.eye(4))
    exact = np.array_equal(identity, data[..., 0]) and support.all()
    raw, static, composed, oracle = np.median(rms, axis=0)
    passed = np.median(delta) < 1. and composed < min(raw, static) and max(gradient) < 1.e-6 and exact
    return dict(poses=len(POSES), errors_mm=delta, median_mm=float(np.median(delta)),
                raw=float(raw), field=float(static), composed=float(composed), oracle=float(oracle),
                max_gradient_difference=max(gradient), identity=bool(exact), passed=bool(passed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    target = parser.parse_args().out
    target.mkdir(mode=0o700, exist_ok=True, parents=True)
    seal(target / "phantom.json", challenge())
