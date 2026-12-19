"""Explain held-out *untransformed* PIE ComBat predictions on the input scale."""
from dataclasses import dataclass

import numpy as np
import patsy

from pie.imaging.harmonize import _batches, _values


@dataclass(frozen=True)
class CombatTerms:
    """Arrays have shape (observations, fitted features) in original order.

    These matrices contain individual measurements. Report aggregates only.
    """

    center: np.ndarray
    location: np.ndarray
    multiplier: np.ndarray
    after_location: np.ndarray
    adjusted: np.ndarray


def combat_terms(model, frame):
    """Decompose standard PIE ComBat without fitting anything on held-out data.

    The location correction is subtracted from the observation. The residual
    about the covariate-adjusted center is then multiplied by delta ** -0.5.
    This diagnostic identity does not refit a mean-only ComBat estimator.
    """
    if model["label"]:
        raise ValueError("Use a prediction-mode ComBat model")
    _, idx = _batches(frame, model["batch"], model["levels"])
    clipped = frame.assign(**{c: frame[c].clip(lo, hi) for c, (lo, hi) in model["ranges"].items()})
    design = patsy.build_design_matrices([model["design"]], clipped, NA_action="raise")[0]
    center = model["grand"] + np.asarray(design)[:, 1:] @ model["beta"]
    location = np.sqrt(model["var"]) * model["gamma"][idx]
    multiplier = 1 / np.sqrt(model["delta"][idx])
    shifted = _values(frame, model["features"]) - location
    adjusted = center + (shifted - center) * multiplier
    return CombatTerms(center, location, multiplier, shifted, adjusted)
