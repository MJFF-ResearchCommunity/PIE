"""Collect verified physical frames and independent quality samples before scoring."""
import json

import nibabel as nib
import numpy as np

from nigral_transfer_inputs import extension
from pie.imaging.coordinate_observations import Acquisition, background_scale, local_series
from pie.imaging.coordinate_transfer import GradientFrames, axis_distances
from pie.imaging.diffusion_trace import RigidFrame
from pie.imaging.repeat_diffusion import repeat_gradients
from prepare_paired_dwi import records, signature
from recover_coordinate_motion import later_files, read_locked

LOCKS = {"later": "bad51ce1f940e75b1ae90d818be42447004b3754538696c0941ae6d1a11ed0ba",
         "scanner": "fb2b7620753fd4fb7ffc485e0779857d37c7925fd41cb59544d9e0129c1eed4e"}
CONTROLS = "5e8c19b7b533be284393318f668d1e75e75b1d22e60547172007a6e98ef98d25"


def _sources(out, paths, panel):
    _, later, baseline, transfer, previous = paths
    if panel == "later":
        trace = out / "trace_manifest.json"
        # Before reuse, verify trace identity and independently recompute its effects.
        checks = read_locked(trace, "f224ef5b732440ecb028cc735b373f741eb699f19563bad4596be12d52ba57d9")
        if (len(checks) != 14 or len(set(checks)) != 14
                or any(len(bytes.fromhex(c)) != 32 for c in checks)):
            raise ValueError("Incomplete trace manifest")
        for i, (path, folder, _) in enumerate(later_files(later, baseline)):
            motion = read_locked(out / "traces" / f"motion_{i}.json", checks[i])
            yield path, np.loadtxt(folder / "directions.txt"), motion
    elif panel == "scanner":
        controls = read_locked(transfer / "controls.json", CONTROLS)
        rows = records(previous)+extension(transfer)
        for i, ((root, index, path, _, _), key) in enumerate(zip(rows, controls, strict=True)):
            saved = read_locked(transfer / "alignment" / str(i) / "control.json", key)
            info = read_locked(root / "corrected" / str(index) / "movement.json", saved["correction"])
            if not info["topup"] or not info["bvecs_rotated"] or info["eddy"]:
                raise ValueError("Unexpected scanner correction")
            yield path.with_suffix(".nii.gz"), np.array(info["bvecs"]), None
    else:
        raise ValueError("Unknown study panel")


def _background(image, indices):
    # Decompress the source only once. Avoid copying a full scaled float64 series.
    proxy = image.dataobj
    raw = proxy.get_unscaled()
    return [background_scale(np.asarray(raw[..., i], float)*proxy.slope+proxy.inter) for i in indices]


def _validate_grid(image, sample, path):
    attrs = json.loads(path.with_name(path.name.split(".nii")[0]+".json").read_bytes())
    if (attrs.get("PatientPosition") != "HFS" or image.header.get_xyzt_units()[0] != "mm"
            or not np.array_equal(sample["shape"], image.shape[:3])
            or not np.allclose(image.affine, sample["grid"], atol=1.e-4, rtol=0)
            or abs(attrs["EchoTime"]*1000-float(sample["echo"])) > 1.e-5):
        raise ValueError("Unexpected position, grid or echo")
    # dcm2niix can flip storage axes. Compare the two unsigned in-plane axes.
    dicom = np.asarray(attrs["ImageOrientationPatientDICOM"], float).reshape(2, 3)
    axes = (np.diag([-1., -1., 1.]) @ image.affine[:3, :2]).T
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    if not np.allclose(np.abs(np.sum(axes*dicom, axis=1)), 1., atol=1.e-3, rtol=0):
        raise ValueError("Physical orientation mismatch")


def _channels(motion, source, b, original, corrected, delta):
    channels = dict(bound=delta.tolist())
    if motion is None:
        return channels
    inputs = np.flatnonzero(b != 250)
    if (motion["source"] != source or motion["indices"] != inputs.tolist()
            or len(motion["frames"]) != len(inputs)):
        raise ValueError("Mismatched trace source or schedule")
    frames = [RigidFrame(**row) for row in motion["frames"]]
    chosen = [r for r, val in zip(frames, b[inputs], strict=True) if val == b.max()]
    angles = np.array([r.angle_deg for r in chosen])
    # ITK matrices map fixed LPS into moving LPS. Pull gradients back to fixed RAS.
    flip = np.diag([-1., -1., 1.])
    reconstructed = np.column_stack([flip @ np.asarray(r.matrix).T @ flip @ g
                                     for r, g in zip(chosen, original.T, strict=True)])
    if (np.any(delta > angles+1.e-4)
            or not np.allclose(reconstructed, corrected, atol=1.e-5, rtol=0)):
        raise ValueError("Rigid trace disagrees with physical gradient table")
    channels.update(translation=[r.shift_mm for r in chosen], angle=angles.tolist())
    return channels


def _acquisition(item, sample, path, saved, motion):
    if signature(path) != item["source"] or not np.array_equal(sample["to_source"], item["mapping"]):
        raise ValueError("Original image or physical transform changed")
    image = nib.load(path)
    _validate_grid(image, sample, path)
    name = path.with_name(path.name.split(".nii")[0])
    b, v, _ = repeat_gradients(image.shape, np.loadtxt(str(name)+".bval"),
                               np.loadtxt(str(name)+".bvec"), nominal=True)
    take = np.isin(b, [0, 500, 1500]) if motion is not None else np.ones(len(b), bool)
    corrected = saved
    if motion is not None:
        corrected = saved[:, b[b != 250] != 1000]
    count = 60 if motion is not None else 50
    if (not np.array_equal(b[take], sample["b"]) or not np.array_equal(corrected, sample["v"])
            or np.sum(b == b.max()) != count):
        raise ValueError("Gradient ordering differs")
    high = b == b.max()
    r = sample["to_source"][:3, :3]
    frames = GradientFrames.from_native(v[:, high], corrected[:, high[take]], image.affine, r)
    aligned = r.T @ frames.anatomy
    delta = axis_distances(frames.scanner, aligned)
    channels = _channels(motion, item["source"], b, frames.scanner, aligned, delta)
    blocks = tuple(local_series(sample, side) for side in (0, 1))
    scales = _background(image, np.flatnonzero(high))
    return Acquisition(frames, v[:, high], r, blocks, b[take], scales, channels)


def pairs(out, paths, panel):
    visits = paths[0]
    inventory = read_locked(visits / (panel+"_inputs.json"), LOCKS[panel])
    sources = _sources(out, paths, panel)
    previous = None
    for i, (row, (path, saved, motion)) in enumerate(zip(inventory, sources, strict=True)):
        file = visits / panel / f"{i}.npz"
        if signature(file) != row["digest"]:
            raise ValueError("Frozen neighborhood changed")
        with np.load(file, allow_pickle=False) as sample:
            current = _acquisition(row, sample, path, saved, motion)
        if i % 2:
            yield previous, current
        else:
            previous = current
