"""Opt-in log-scale ComBat for strictly positive regional MRI volumes.

Use one training acquisition per person and scanner. Models are for new
people on the calibrated machines. Keep fitted objects in the study workspace.
The paired mode uses person fixed effects at training time only. It cannot
estimate scanner-specific residual scales. See documentation/volume_combat.md.
"""
from dataclasses import dataclass, field
import re

import numpy as np
import pandas as pd

from pie.imaging.harmonize import combat, combat_apply
from pie.imaging.scanner_offsets import _read


def _mean_only(gamma):
    """Parametric mean-only posterior (neuroCombat, unit n and delta)."""
    prior = gamma.mean(axis=1, keepdims=True)
    t2 = gamma.var(axis=1, ddof=1, keepdims=True)
    return (t2 * gamma + prior) / (t2 + 1.0)


def paired_log_shifts(values):
    """Estimate mean-only EB log shifts from a person x scanner x feature array.

    Use a complete panel, with positive volumes in the same feature order for
    each scanner. Returns an array of shape (scanners, features). This low-level
    kernel assumes that the caller has already checked identities and balance.
    """
    values = np.asarray(values)
    if (values.ndim != 3 or min(values.shape) < 2 or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError("Expected a positive, finite person by scanner by feature panel")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        y = np.log(values.astype(float))
        within = y - y.mean(axis=1, keepdims=True)
        shift = within.mean(axis=0)
        sd = np.sqrt(np.mean((within - shift) ** 2, axis=(0, 1)))
        if (sd <= 64 * np.finfo(float).eps * np.maximum(1, np.abs(y).max(axis=(0, 1)))).any():
            raise ValueError("No residual variation after person and scanner effects")
        return sd * _mean_only(shift / sd)


def _ids(s):
    if s.isna().any() or s.astype(str).str.strip().eq("").any():
        raise ValueError("Missing participant or scanner identifiers")
    ids = s.astype(str)
    if s.nunique() != ids.nunique():
        raise ValueError("Ambiguous identifier encoding")
    return ids


def _covariates(frame, names):
    if names:
        if not set(names).issubset(frame) or any(
            not pd.api.types.is_numeric_dtype(frame[k]) or pd.api.types.is_complex_dtype(frame[k])
            for k in names
        ):
            raise ValueError("Expected numeric covariates")
        if not np.isfinite(frame[list(names)].to_numpy(float, na_value=np.nan)).all():
            raise ValueError("Expected finite covariates")


@dataclass(frozen=True, repr=False)
class VolumeCombat:
    mode: str
    features: tuple
    scanner: str
    subject: str
    training_subjects: frozenset = field(repr=False)
    levels: tuple
    covariate_ranges: dict
    dropped_constants: tuple
    _shifts: object = field(repr=False)
    _model: object = field(repr=False)

    def outside_training_range(self, frame):
        """Row flag for marginal extrapolation. Not a joint overlap test."""
        _covariates(frame, tuple(self.covariate_ranges))
        flags = pd.Series(False, index=frame.index)
        for name, (low, high) in self.covariate_ranges.items():
            flags |= ~frame[name].between(low, high)
        return flags

    def apply(self, frame):
        """Transform held-out observations individually. No clipping or refit."""
        x = _read(frame, self.features, self.subject, self.scanner)
        if not self.training_subjects.isdisjoint(_ids(frame[self.subject])):
            raise ValueError("Participant overlap with training data")
        sites = _ids(frame[self.scanner])
        idx = pd.Index(self.levels).get_indexer(sites)
        if (idx < 0).any():
            raise ValueError("Uncalibrated scanner")
        cols = list(self.features)
        with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
            z = np.log(x)
            if self._model is None:
                adjusted = z - self._shifts[idx]
            else:
                _covariates(frame, tuple(self.covariate_ranges))
                work = frame.copy()
                work[cols] = z
                for c in self.covariate_ranges:
                    work[c] = work[c].astype(float)
                adjusted = combat_apply(self._model, work)[cols].to_numpy(float)
            volumes = np.exp(adjusted)
        if not np.isfinite(volumes).all() or (volumes <= 0).any():
            raise FloatingPointError("Invalid back-transformed volume")
        out = frame.copy()
        out[cols] = volumes
        return out


def fit_volume_combat(frame, features, *, mode, subject="sub", scanner="scanner", covariates=()):
    """Fit on training rows only. Modes are paired_location, location, location_scale.

    paired_location estimates scanner effects after removing each person's
    mean log volume. This requires fully crossed data. The other modes use
    numeric linear covariates, dropping constants within training only.
    Do not supply outcome labels. Location-only corrections require no
    test covariates. Exponentiation maps a measurement back to its physical
    units and does not estimate an arithmetic conditional mean.
    """
    if mode not in ("paired_location", "location", "location_scale"):
        raise ValueError("Unknown volume ComBat mode")
    if isinstance(features, str) or isinstance(covariates, str):
        raise ValueError("Expected sequences of features and covariates")
    features, covariates = tuple(features), tuple(covariates)
    columns = (subject, scanner, *features, *covariates)
    if len(features) < 2 or len(set(columns)) != len(columns):
        raise ValueError("At least two features and distinct columns required")
    if mode == "paired_location" and covariates:
        raise ValueError("Paired location uses person effects without other covariates")
    if any(not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", c) for c in covariates):
        raise ValueError("Use simple numeric covariate column names")
    x = _read(frame, features, subject, scanner)
    people, sites = _ids(frame[subject]), _ids(frame[scanner])
    levels = tuple(sorted(sites.unique()))
    if len(levels) < 2 or frame.duplicated([subject, scanner]).any():
        raise ValueError("Expected unique person-scanner pairs on at least two scanners")
    if sites.value_counts().min() < 2:
        raise ValueError("Require two or more people per scanner")
    _covariates(frame, covariates)
    ranges = {c: (float(frame[c].min()), float(frame[c].max()))
              for c in covariates if frame[c].nunique() > 1}
    dropped = tuple(c for c in covariates if c not in ranges)
    model = shifts = None
    if mode == "paired_location":
        if len(frame) != people.nunique() * len(levels):
            raise ValueError("Expected a complete paired panel")
        order = np.lexsort((sites.to_numpy(), people.to_numpy()))
        shifts = paired_log_shifts(x[order].reshape(-1, len(levels), len(features)))
    else:
        work = frame.copy()
        for c in ranges:
            work[c] = work[c].astype(float)
        work[list(features)] = np.log(x)
        if len(frame) <= len(levels) + len(ranges):
            raise ValueError("No residual degrees of freedom")
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            _, fitted = combat(work, features, scanner, list(ranges), nonlinear=(),
                               eb=mode == "location_scale")
            if (not np.isfinite(fitted["var"]).all() or
                    (np.sqrt(fitted["var"]) <= 64 * np.finfo(float).eps *
                     np.maximum(1, np.abs(np.log(x)).max(axis=0))).any()):
                raise ValueError("Insufficient residual variation")
            if mode == "location":
                shifts = np.sqrt(fitted["var"]) * _mean_only(fitted["gamma"])
            else:
                model = fitted
    return VolumeCombat(mode, features, scanner, subject, frozenset(people), levels,
                        ranges, dropped, shifts, model)
