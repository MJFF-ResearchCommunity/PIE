"""Signal-independent spatial matching and opposite-encoding image checks."""
from itertools import product
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory

import nibabel as nib
from nibabel.affines import apply_affine
import numpy as np
from scipy.ndimage import affine_transform
from scipy.spatial import cKDTree

from .nigral_sampling import _affine, _rigid


def locate_samples(data, rows):
    """Recover indices only for unique, exact full-series matches on an original grid.

    This restores coordinates to an archived sample with no saved index table.
    It must never be used to identify corresponding tissue across scans.
    """
    image, y = np.asarray(data), np.asarray(rows)
    if (image.ndim != 4 or y.ndim != 2 or image.shape[-1] != y.shape[-1]
            or not len(y) or y.shape[1] < 3 or not np.isfinite(y).all()):
        raise ValueError("Expected finite archived rows from this volume")
    coords = []
    for row in y:
        select = image[..., 0] == row[0]
        for j in (1, 2):
            select &= image[..., j] == row[j]
        points = np.argwhere(select)
        if len(points) > 10000:
            raise ValueError("Ambiguous image signature")
        candidates = image[tuple(points.T)]
        hits = points[np.all(candidates == row, axis=1)]
        if len(hits) != 1:
            raise ValueError("Archived sample does not match exactly one voxel")
        coords.append(hits[0])
    result = np.asarray(coords)
    if len(np.unique(result, axis=0)) != len(result):
        raise ValueError("Duplicate archived coordinates")
    return result


def _centers(coords, affine, side):
    pts, hemi = np.asarray(coords), np.asarray(side)
    if (pts.ndim != 2 or pts.shape[1] != 3 or pts.dtype.kind not in "iu"
            or np.any(pts < 0) or hemi.shape != (len(pts),) or not np.isin(hemi, (1, 2)).all()
            or len(np.unique(pts, axis=0)) != len(pts)):
        raise ValueError("Expected unique integer grid coordinates and side labels")
    return apply_affine(_affine(affine), pts)


def mutual_voxels(first, second, fixed_to_moving):
    """Match same-side centers by reciprocal nearest neighbors in physical RAS.

    Each input is (indices, affine, sides). No signal, quality or fit filtering
    is allowed before this operation. An exact distance tie is ambiguous.
    """
    left, right = _centers(*first), _centers(*second)
    left = apply_affine(_rigid(fixed_to_moving), left)
    corners = np.array(list(product((-.5, .5), repeat=3)))
    limit = max(np.max(np.linalg.norm(corners @ np.asarray(grid[1])[:3, :3].T, axis=1))
                for grid in (first, second))
    pairs = []
    for code in (1, 2):
        i, j = [np.flatnonzero(np.asarray(grid[2]) == code) for grid in (first, second)]
        if not len(i) or not len(j):
            continue
        da, fa = cKDTree(right[j]).query(left[i], k=2)
        db, fb = cKDTree(left[i]).query(right[j], k=2)
        reverse = fa[:, 0]
        use = ((fb[reverse, 0] == np.arange(len(i))) & (da[:, 0] <= limit)
               & (da[:, 1] - da[:, 0] > 1.e-9) & (db[reverse, 1] - db[reverse, 0] > 1.e-9))
        pairs.extend(zip(i[use], j[reverse[use]]))
    idx = np.asarray(pairs, int).reshape(-1, 2)
    return idx, np.linalg.norm(left[idx[:, 0]] - right[idx[:, 1]], axis=1)


def register_baselines(a, b):
    """Align mean b0 images, with nearest-neighbor brain-mask overlap in fixed space."""
    from .dwi import _b0_brain
    from .nigral_alignment import rigid_alignment

    _, tx = rigid_alignment(a, b)
    fixed, moving = [_b0_brain(np.asarray(im.dataobj)) for im in (a, b)]
    matrix = np.linalg.inv(_affine(b.affine)) @ _rigid(tx) @ _affine(a.affine)
    warped = affine_transform(moving.astype(np.uint8), matrix, output_shape=a.shape, order=0) > 0
    if not fixed.any() or not warped.any():
        raise ValueError("Empty registration mask")
    return tx, float(2 * (fixed & warped).sum() / (fixed.sum() + warped.sum()))


def image_correlation(first, second, mask):
    """Evaluate the same spatial samples before and after distortion correction."""
    x, y, valid = np.asarray(first), np.asarray(second), np.asarray(mask)
    if (x.shape != y.shape or x.shape != valid.shape or valid.dtype != bool or x.ndim != 3
            or valid.sum() < 2 or not all(z.dtype.kind in "uif" and np.isfinite(z[valid]).all()
                                          and z[valid].min() < z[valid].max()
                                          for z in (x, y))):
        raise ValueError("Invalid masked image pair")
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def heldout_topup(forward, reverse, metadata, opposite, mask, *, fsl_dir, scratch, export_field=False):
    """Train only on frame zero of each b0 stack. Apply to separate last frames.

    With export_field, return (metrics, field in Hz, forward trilinear check).
    These arrays use the first forward b0 grid. The original image-similarity
    diagnostic retains FSL's default interpolation.
    """
    from .dwi_acquisition import pe_row

    if (any(len(im.shape) != 4 or im.shape[-1] < 2 or not np.isfinite(im.dataobj).all()
            for im in (forward, reverse)) or forward.shape[:3] != reverse.shape[:3]
            or not np.allclose(forward.affine, reverse.affine, atol=1.e-4, rtol=0)):
        raise ValueError("Need matched physical grids and two measured b0s per direction")
    rows = np.stack([pe_row(metadata), pe_row(opposite)])
    if not np.array_equal(rows[0, :3], -rows[1, :3]) or any(n % 2 for n in forward.shape[:3]):
        raise ValueError("Require opposite phase directions and even dimensions")
    a, b = [np.asarray(im.dataobj, np.float32) for im in (forward, reverse)]
    raw = image_correlation(a[..., -1], b[..., -1], mask)
    root = Path(fsl_dir).resolve()
    env = dict(os.environ, FSLDIR=str(root), FSLOUTPUTTYPE="NIFTI", OMP_NUM_THREADS="1",
               PATH=str(root / "bin") + os.pathsep + os.environ["PATH"])
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)

        def call(name, *args):
            subprocess.run([str(root / "bin" / name), *args], cwd=folder, env=env,
                           capture_output=True, check=True, timeout=1800)

        np.savetxt(folder / "pe.txt", rows, fmt="%.12g")
        train = np.stack((a[..., 0], b[..., 0]), axis=-1)
        nib.save(nib.Nifti1Image(train, forward.affine), folder / "train.nii")
        call("topup", "--imain=train.nii", "--datain=pe.txt", "--out=field",
             *(["--fout=hz"] if export_field else []),
             f"--config={root / 'etc' / 'flirtsch' / 'b02b0_2.cnf'}", "--nthr=1")
        corrected = []
        for i, data in enumerate((a, b), 1):
            nib.save(nib.Nifti1Image(data[..., -1:], forward.affine), folder / f"test{i}.nii")
            call("applytopup", f"--imain=test{i}.nii", "--datain=pe.txt", f"--inindex={i}",
                 "--topup=field", "--method=jac", f"--out=corrected{i}")
            image = nib.load(folder / f"corrected{i}.nii")
            if not np.allclose(image.affine, forward.affine, atol=1.e-4, rtol=0):
                raise ValueError("Correction changed physical grid")
            corrected.append(np.asarray(image.dataobj).squeeze())
        metrics = dict(raw=raw, corrected=image_correlation(*corrected, mask))
        if not export_field:
            return metrics
        call("applytopup", "--imain=test1.nii", "--datain=pe.txt", "--inindex=1",
             "--topup=field", "--method=jac", "--interp=trilinear", "--out=check")
        arrays = []
        for name in ("hz", "check"):
            img = nib.load(folder / (name + ".nii"))
            data = np.asarray(img.dataobj, np.float32).squeeze()
            if (data.shape != a.shape[:3] or not np.isfinite(data).all()
                    or not np.allclose(img.affine, forward.affine, rtol=0, atol=1.e-4)):
                raise ValueError("Invalid field or reference grid")
            arrays.append(data.copy())
        return metrics, *arrays


def rigid_ras_map(transform):
    """Read a centered ANTs affine as fixed-to-moving RAS and verify point mappings."""
    params = np.asarray(transform.parameters, float)
    if params.shape != (12,):
        raise ValueError("Expected a single 3D affine transform")
    matrix = np.eye(4)
    matrix[:3, :3] = params[:9].reshape(3, 3)
    matrix[:3, 3] = transform.apply_to_point((0., 0., 0.))
    flip = np.diag([-1., -1., 1., 1.])
    tx = _rigid(flip @ matrix @ flip)
    landmarks = np.array([[13., -25., 31.], [0., 0., 0.], [-37., 44., 9.], [19., 6., -75.]])
    signs = np.array([-1., -1., 1.])
    expected = np.array([transform.apply_to_point(tuple(p * signs)) for p in landmarks]) * signs
    if not np.allclose(expected, apply_affine(tx, landmarks), atol=1.e-4, rtol=0):
        raise ValueError("Transformation does not preserve physical landmarks")
    return tx


def rigid_moments(fixed, moving):
    """Alternate rigid cross-contrast registration with intensity-moment initialization."""
    import ants
    from .dwi import _to_ants
    from .nigral_alignment import _volume

    _volume(fixed)
    _volume(moving)
    with TemporaryDirectory() as folder:
        result = ants.registration(_to_ants(fixed), _to_ants(moving), type_of_transform="Rigid",
                                   aff_metric="mattes", random_seed=20261219,
                                   outprefix=folder + "/registration")
        paths = result["fwdtransforms"]
        if len(paths) != 1 or not paths[0].endswith(".mat"):
            raise ValueError("Need a single rigid transformation")
        return rigid_ras_map(ants.read_transform(paths[0]))
