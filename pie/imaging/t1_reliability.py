"""T1 quality-control measurements, for review only. See documentation/t1_reliability.md."""
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

from pie.imaging.fastsurfer import ETIV_SCALE


def _array(image):
    if len(image.shape) != 3 or min(image.shape) < 10:
        raise ValueError("Expected a three-dimensional image")
    a = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(a).all() or not np.isfinite(image.affine).all():
        raise ValueError("Nonfinite image or affine")
    return a


def _linear(path):
    text = Path(path).read_text()
    if text.count("Linear_Transform =") != 1 or "Transform_Type = Linear;" not in text:
        raise ValueError("Expected one linear Talairach transform")
    vals = text.split("Linear_Transform =", 1)[1].split(";")[0].split()
    m = np.eye(4)
    m[:3] = np.asarray(vals, float).reshape(3, 4)
    if not np.isfinite(m).all() or np.linalg.det(m[:3, :3]) <= 0:
        raise ValueError("Invalid Talairach transform")
    return m


@dataclass(frozen=True)
class AtlasAlignment:
    etiv_mm3: float
    mask_dice: float
    coverage: float
    spill: float
    center_mm: float
    extent_x: float
    extent_y: float
    extent_z: float

    @property
    def review(self):
        """Candidate external screen. No automatic exclusion or correction."""
        return self.spill > .08 or self.coverage < .80 or self.mask_dice < .88


@lru_cache(maxsize=2)
def _template(path, mtime):
    img = nib.load(path)
    arr = _array(img)
    if arr.max() <= 0:
        raise ValueError("Empty atlas")
    # Fixed 2-mm sampling of the 1-mm FreeSurfer MNI305 mask.
    if arr.shape != (256, 256, 256) or not np.allclose(
            img.affine, [[-1,0,0,128], [0,0,1,-128], [0,-1,0,128], [0,0,0,1]]):
        raise ValueError("Expected FreeSurfer mni305.mask.cor.mgz")
    mask = arr[::2, ::2, ::2] > (.5 * arr.max())
    return mask, img.affine @ np.diag([2., 2., 2., 1.]), _geometry(mask)


def _geometry(mask):
    """Centroid and central 98% extent from axis histograms."""
    center, spans = [], []
    for i in range(3):
        mass = mask.sum(axis=tuple(j for j in range(3) if j != i))
        if mass.sum() == 0:
            raise ValueError("Empty registered brain mask")
        center.append(np.average(np.arange(len(mass)), weights=mass))
        lo, hi = np.searchsorted(mass.cumsum(), np.array([.01, .99]) * mass.sum())
        spans.append(hi - lo + 1)
    return np.array(center), np.array(spans)


def atlas_alignment(mask_file, transform_file, *, template=None):
    """Assess a single T1 independently of all repeat visits.

    Inputs must be the FastSurfer mask and associated FreeSurfer talairach.xfm
    (source scanner RAS to MNI305 RAS). Use the installed FreeSurfer atlas.
    This is a geometric audit. It does not replace the AFD validity check.
    """
    if template is None:
        fs = os.environ.get("PIE_FREESURFER_HOME") or os.environ.get("FREESURFER_HOME")
        if not fs:
            raise ValueError("Supply a template or configure FreeSurfer")
        template = Path(fs) / "average" / "mni305.mask.cor.mgz"
    path = Path(template).resolve()
    target, ras, (center, span) = _template(str(path), path.stat().st_mtime_ns)
    xfm = _linear(transform_file)
    image = nib.load(mask_file)
    src = _array(image)
    if np.any(src < 0) or np.any((src > 0) & (src != src.max())):
        raise ValueError("Expected a binary brain mask")
    to_source = np.linalg.solve(xfm @ image.affine, ras)
    warped = ndimage.affine_transform((src > 0).astype(np.uint8), to_source,
                                      output_shape=target.shape, order=0, prefilter=False) > 0
    c, s = _geometry(warped)
    n, k, hit = warped.sum(), target.sum(), (warped & target).sum()
    return AtlasAlignment(float(ETIV_SCALE / np.linalg.det(xfm[:3, :3])),
                          float(2 * hit / (n + k)), float(hit / k), float(1 - hit / n),
                          float(2 * np.linalg.norm(c - center)), *map(float, (s / span)[[0, 2, 1]]))


@dataclass(frozen=True)
class T1Sharpness:
    edge_strength: float
    gradient_concentration: float
    edge_to_noise: float
    entropy: float
    peak_fraction: float
    local_cv: float
    relative_gradient: float
    directional_spread: float
    short_range_variation: float
    long_range_variation: float
    high_frequency_fraction: float
    mean_entropy_focus: float


def t1_sharpness(path):
    """Native T1 edge and intensity summaries within a central head region.

    Single 3D structural scan. Compare within one acquisition protocol.
    No face, outside-air, diagnosis, visit or segmentation features are used
    to calculate the summaries. A score is not a diagnosis of motion.
    """
    image = nib.as_closest_canonical(nib.load(path))
    v = _array(image)
    steps = np.linalg.norm(image.affine[:3, :3], axis=0)
    if (steps < .6).any() or (steps > 1.4).any() or (steps * v.shape < [128, 145, 125]).any():
        raise ValueError("Expected whole-head 3D T1 at 0.6 to 1.4 mm")
    small = v[::3, ::3, ::3]
    lo, hi = np.percentile(small, [1, 99.5])
    if hi <= lo:
        raise ValueError("No usable image contrast")
    # Centre on the approximate foreground, shifting toward the cerebrum.
    ctr = np.array(ndimage.center_of_mass(small > (lo + .28 * (hi - lo)))) * 3
    ctr[2] += 12 / steps[2]
    r = np.array([53., 63., 46.]) / steps
    start = np.floor(ctr-r).astype(int)
    stop = np.ceil(ctr+r).astype(int) + 1
    if (start < 0).any() or (stop > v.shape).any():
        raise ValueError("Truncated centre region")
    roi = v[tuple(map(slice, start, stop))]
    ax = [((np.arange(a,b)-c)/d)**2 for a,b,c,d in zip(start,stop,ctr,r)]
    core = (ax[0][:,None,None] + ax[1][None,:,None] + ax[2][None,None,:]) < 1
    high = np.percentile(roi[core], 98)
    if high <= lo:
        raise ValueError("Empty central region")
    u = np.clip((roi.astype(np.float32) - float(lo)) / float(high-lo), 0, 1.3)
    # Central differences in physical units. Gradient concentration is the
    # KL divergence of normalized gradient mass from a uniform distribution.
    grad = np.gradient(u, *steps)
    g2 = sum(a * a for a in grad)
    g = np.sqrt(g2[core]).astype(float)
    if g.mean() <= 1e-10:
        raise ValueError("Flat central region")
    norm = g / g.mean()
    nonzero = norm[norm > 0]
    pct = np.percentile(g, [50, 95, 99.5])
    hist = np.histogram(u[core], bins=104, range=(0, 1.3))[0].astype(float)
    hist /= hist.sum()
    prob = hist[hist > 0]
    sm = ndimage.gaussian_filter(u, 1.5 / steps)
    coarse = np.sqrt(sum(a*a for a in np.gradient(sm, *steps))[core])
    energy = np.array([np.mean(np.square(a[core]), dtype=float) for a in grad])
    m = ndimage.uniform_filter(u, 3)
    sd = np.sqrt(np.maximum(ndimage.uniform_filter(u*u, 3) - m*m, 0))
    bright = core & (m > .7)
    if bright.sum() < 1000:
        raise ValueError("Insufficient bright tissue")
    noise = np.percentile(sd[bright]/m[bright], 10)
    focus = u[core].astype(float)
    focus = focus[focus > 0]/np.linalg.norm(focus)
    vals = [pct[1], nonzero @ np.log(nonzero) / norm.size,
            pct[2] / max(pct[0], 1.e-8), -prob @ np.log(prob),
            np.convolve(hist, np.ones(4), mode="valid").max(), noise,
            np.sqrt(np.mean(g*g)/max(np.mean(coarse*coarse), 1.e-12)),
            energy.std()/energy.mean(), np.mean(np.abs(u[core]-sm[core])),
            np.std(sm[core]), np.mean((u[core]-sm[core])**2)/max(np.var(u[core]), 1.e-12),
            -(focus @ np.log(focus))/(np.sqrt(core.sum()) * .5 * np.log(core.sum()))]
    if not np.isfinite(vals).all():
        raise ValueError("Undefined sharpness measures")
    return T1Sharpness(*map(float, vals))



NATIVE = tuple(T1Sharpness.__annotations__)
MRIQC = ("cjv", "cnr", "efc", "fber", "fwhm_avg", "fwhm_x", "fwhm_y",
         "fwhm_z", "qi_1", "snr_wm", "snr_gm", "snr_csf", "snr_total")


def _matrix(frame, columns):
    if not frame.columns.is_unique or not set(columns).issubset(frame):
        raise ValueError("Missing or duplicated quality metrics")
    x = frame[list(columns)].to_numpy(dtype=float)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected finite quality metrics")
    return x


def _subjects(frame, key):
    if key not in frame or frame[key].isna().any() or frame[key].astype(str).str.strip().eq("").any():
        raise ValueError("Need complete participant IDs")
    return frame[key].astype(str)


@dataclass(frozen=True, repr=False)
class T1ReviewModel:
    """A within-protocol, person-separated review score. Keep fitted objects private."""
    columns: tuple
    threshold: float
    subject: str
    protocol: str
    _level: str
    _training: frozenset = field(repr=False)
    _estimator: object = field(repr=False)

    def apply(self, frame):
        """Return scores and review flags, preserving input row order and all original values."""
        import pandas as pd
        x = _matrix(frame, self.columns)
        if self._training.intersection(_subjects(frame, self.subject)):
            raise ValueError("Calibration person in evaluation data")
        if not _subjects(frame, self.protocol).eq(self._level).all():
            raise ValueError("Out-of-protocol application")
        score = self._estimator.decision_function(x)
        if not np.isfinite(score).all():
            raise ValueError("Invalid review score")
        return pd.DataFrame({"motion_score": score, "motion_review": score >= self.threshold},
                            index=frame.index)


def fit_t1_review(frame, *, source="native", subject="sub", protocol="protocol", motion="motion"):
    """Calibrate on paired motion/still scans within one acquisition protocol.

    Supply at least 20 independent calibration participants, one still and
    one deliberate-motion image each. Features are fixed by source. No
    acquisition labels, subject codes, outcome labels or visit metadata
    enter the feature matrix. The operating point is the 95th percentile
    of training still scores. Do not estimate specificity on those rows.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if source not in ("native", "mriqc"):
        raise ValueError("Unknown quality measure source")
    cols = NATIVE if source == "native" else MRIQC
    if len({subject, protocol, motion, *cols}) != 3 + len(cols):
        raise ValueError("Identifiers and labels must be separate from features")
    x = _matrix(frame, cols)
    ids = _subjects(frame, subject)
    level = _subjects(frame, protocol)
    if level.nunique() != 1 or motion not in frame or not frame[motion].isin([0, 1]).all():
        raise ValueError("Need a single protocol and binary calibration labels")
    y = frame[motion].to_numpy(dtype=int)
    if (ids.nunique() < 20 or not ids.value_counts().eq(2).all() or
            not frame[motion].groupby(ids, observed=True).sum().eq(1).all()):
        raise ValueError("Need at least 20 complete calibration pairs")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, tol=1.e-8))
    model.fit(x, y)
    if (model[-1].n_iter_ >= 2000).any():
        raise ValueError("Quality model failed to converge")
    control = model.decision_function(x[y == 0])
    if np.ptp(control) < 1.e-9:
        raise ValueError("Degenerate calibration")
    return T1ReviewModel(cols, float(np.quantile(control, .95)), subject, protocol,
                         level.iloc[0], frozenset(ids), model)


@dataclass(frozen=True)
class HeadSizeCheck:
    status: str
    spread: float
    review_indices: tuple


def etiv_consistency(etiv_mm3):
    """Review one adult's repeat eTIV measurements without altering them.

    A discordant pair has no identifiable culprit. Isolate a suspect scan
    only when every other measurement agrees within 5% and exactly one
    differs by more than 10% from that consensus. A review signal cannot
    establish accuracy or detect the same systematic error at every visit.
    """
    v = np.asarray(etiv_mm3, dtype=float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("Supply one person's finite, positive eTIV values")
    if len(v) == 1:
        return HeadSizeCheck("single", float("nan"), ())
    spread = float(v.max()/v.min()-1)
    if v.max() <= v.min()*1.10:
        return HeadSizeCheck("stable" if v.max() <= v.min()*1.03 else "intermediate", spread, ())
    if len(v) > 2:
        flags = []
        for i, x in enumerate(v):
            other = np.delete(v, i)
            ref = np.median(other)
            if other.max() <= 1.05*other.min() and (x > 1.10*ref or x < .90*ref):
                flags.append(i)
        if len(flags) == 1:
            return HeadSizeCheck("isolated", spread, tuple(flags))
    return HeadSizeCheck("discordant", spread, tuple(range(len(v))))
