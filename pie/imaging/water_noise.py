"""Regional pre-interpolation noise diagnostics for magnitude diffusion imaging."""
import numpy as np


def patch_noise(patch):
    """Return effective SD and noise rank for a voxel-by-volume native patch.

    Use the ascending-eigenvalue MP spread test as in Veraart et al. (2016)
    and DIPY local PCA. Require more centered samples than volumes. This
    estimates the dispersion of the noise bulk, not a receiver coil count.
    """
    data = np.asarray(patch, dtype=float)
    if (data.ndim != 2 or data.shape[1] < 2 or data.shape[0] <= data.shape[1]
            or not np.isfinite(data).all()):
        raise ValueError("Patch must contain finite samples and more voxels than volumes")
    n, m = data.shape
    x = data - data.mean(axis=0)
    values = np.linalg.eigvalsh(x.T @ x / n)
    if values[0] <= np.finfo(float).eps * values[-1] * max(n, m):
        raise ValueError("Degenerate noise spectrum")
    for rank in range(m, 1, -1):
        variance = values[:rank].mean()
        if values[rank - 1] - values[0] <= 4 * np.sqrt(rank / n) * variance:
            return float(np.sqrt(variance)), rank
    raise ValueError("No identifiable noise bulk")


def regional_noise(data, region, *, native, radius=2):
    """Median of complete, overlapping local SD estimates at native ROI centers.

    Requires non-interpolated 4D intensities in one acquisition. Spatial
    correlations, parallel reconstruction, signal dependence, Gibbs artifacts
    and motion may affect the scale. This function does not denoise the data.
    """
    x, mask = np.asarray(data), np.asarray(region)
    if (native is not True or x.ndim != 4 or mask.dtype != bool or mask.shape != x.shape[:3]
            or not mask.any() or type(radius) is not int or radius < 1):
        raise ValueError("Expected an original acquisition and nonempty binary region")
    centers = np.argwhere(mask)
    if np.any(centers < radius) or np.any(centers + radius >= np.array(mask.shape)):
        raise ValueError("A native patch extends outside the grid")
    estimates = []
    for center in centers:
        box = tuple(slice(i - radius, i + radius + 1) for i in center)
        estimates.append(patch_noise(x[box].reshape(-1, x.shape[-1])))
    scales, ranks = np.asarray(estimates).T
    return dict(sigma=float(np.median(scales)), quartiles=np.percentile(scales, [25, 75]).tolist(),
                patches=len(scales), median_rank=float(np.median(ranks)))


def overlapping_estimates(data, region, *, native):
    """DIPY MP-PCA signal and pooled effective SD for an original-grid ROI.

    Computes every full patch contributing to each target (a halo of
    twice the patch radius). No padding, patch deletion, or noise-floor
    subtraction. Returns voxel-by-volume data and one pooled SD per voxel.
    This is a separate estimator, never a fallback for regional_noise.
    """
    from dipy.denoise.localpca import mppca

    x, mask = np.asarray(data), np.asarray(region)
    if (native is not True or x.ndim != 4 or mask.dtype != bool or mask.shape != x.shape[:3]
            or not mask.any() or not 2 <= x.shape[-1] < 125):
        raise ValueError("Require native data, binary region and fewer volumes than patch samples")
    centers = np.argwhere(mask)
    lo, hi = centers.min(0) - 4, centers.max(0) + 5
    if np.any(lo < 0) or np.any(hi > np.array(mask.shape)):
        raise ValueError("Insufficient halo for all overlapping native patches")
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    source = np.asarray(x[box], dtype=np.float64)
    if not np.isfinite(source).all() or np.any(np.ptp(source, axis=(0, 1, 2)) == 0):
        raise ValueError("Invalid neighborhood for magnitude denoising")
    denoised, sigma = mppca(source, patch_radius=2, return_sigma=True)
    output, sd = denoised[mask[box]], sigma[mask[box]]
    if not np.isfinite(output).all() or not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError("Invalid overlapping estimate")
    return output, sd
