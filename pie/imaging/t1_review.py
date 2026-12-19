"""Apply PIE's opt-in T1 checks to completed FastSurfer outputs.

This read-only entry point never changes the original segmentation,
statistics, AFD decision or the manifest's T1 quality flags.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from nibabel.filebasedimages import ImageFileError
import numpy as np
import pandas as pd

from pie.imaging import fastsurfer, manifest
from pie.imaging.features import _clean
from pie.imaging.t1_reliability import AtlasAlignment, atlas_alignment, t1_sharpness


@dataclass(frozen=True)
class T1Review:
    segmentation_pass: bool
    etiv_pass: bool
    alignment: AtlasAlignment | None
    issues: tuple

    @property
    def complete(self):
        return self.segmentation_pass and self.etiv_pass and self.alignment is not None

    @property
    def review(self):
        return not self.complete or self.alignment.review


def review_t1_folder(folder, *, template=None):
    """Inspect a FastSurfer subject directory. An incomplete run needs review.

    Uses automated segmentation and registration checks only. Does not
    override an existing manual review, and does not assess motion itself.
    """
    base = Path(folder)
    mri = base / "mri"
    problems = []
    try:
        stats = fastsurfer.parse_stats(base / fastsurfer.STATS_FILE)
        vols = {"vol_" + _clean(k): value for k, value in stats.items() if not k.endswith("Vol")}
        row = {k: vols[k] for k in manifest.T1_NONEMPTY_VOLUMES}
        row["BrainSegVol"] = stats["BrainSegVol"]
        seg = bool(np.isfinite(list(row.values())).all() and manifest.QC["t1"](pd.DataFrame([row])).iat[0])
    except (OSError, KeyError, IndexError, ValueError):
        seg = False
    if not seg:
        problems.append("segmentation")
    try:
        e = fastsurfer.valid_etiv(mri)
        valid = bool(np.isfinite(e) and e > 0)
    except (OSError, ValueError, IndexError, np.linalg.LinAlgError):
        valid = False
    if not valid:
        problems.append("registration or AFD")
    alignment = None
    if valid:
        try:
            alignment = atlas_alignment(mri / "mask.mgz", mri / "transforms" / "talairach.xfm",
                                        template=template)
        except (OSError, ValueError, ImageFileError, EOFError, np.linalg.LinAlgError):
            problems.append("atlas comparison unavailable")
        else:
            if not np.isclose(alignment.etiv_mm3, e, atol=0, rtol=1.e-9):
                raise RuntimeError("Transform disagrees with PIE eTIV")
            if alignment.review:
                problems.append("atlas geometry")
    return T1Review(seg, valid, alignment, tuple(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--folder", type=Path, help="Completed FastSurfer subject directory")
    mode.add_argument("--image", type=Path, help="Single whole-head T1 NIfTI for raw metrics only")
    args = parser.parse_args()
    if args.image:
        result = asdict(t1_sharpness(args.image))
    else:
        review = review_t1_folder(args.folder)
        result = dict(asdict(review), complete=review.complete, review=review.review)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
