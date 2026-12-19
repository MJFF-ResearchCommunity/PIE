"""Paired log-scale scanner calibration for positive, continuous imaging features.

Fit on a balanced travelling panel. Apply only to new participants on the same
machines and protocols. A fitted object retains participant codes for leakage
checks and should stay in the approved environment. This method is exploratory.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _read(frame, features, subject, scanner):
    required = [subject, scanner, *features]
    if not frame.columns.is_unique or not set(required).issubset(frame):
        raise ValueError("Missing or duplicate columns in scanner panel")
    if frame.empty or frame[[subject, scanner]].isna().any().any():
        raise ValueError("Participant and scanner codes are required for every row")
    if not all(pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
               and not pd.api.types.is_complex_dtype(frame[c]) for c in features):
        raise ValueError("Expected real, numeric imaging features")
    x = frame[list(features)].to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(x) & (x > 0)).all():
        raise ValueError("Log calibration requires finite, positive features")
    return x


@dataclass(frozen=True)
class ScannerOffsets:
    """Estimated per-scanner log shifts with participant separation enforced."""

    log_shifts: pd.DataFrame
    training_subjects: frozenset
    subject: str
    scanner: str

    def apply(self, frame):
        """Return a corrected copy in input order. One new scan suffices."""
        columns = list(self.log_shifts.columns)
        x = _read(frame, columns, self.subject, self.scanner)
        if not self.training_subjects.isdisjoint(frame[self.subject]):
            raise ValueError("Held-out participant appeared in calibration")
        if not frame[self.scanner].isin(self.log_shifts.index).all():
            raise ValueError("Uncalibrated scanner")
        shifts = self.log_shifts.loc[frame[self.scanner]].to_numpy(dtype=float)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            values = x / np.exp(shifts)
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError("Invalid corrected volume")
        out = frame.copy()
        out[columns] = values
        return out


def fit_scanner_offsets(frame, features, *, subject="sub", scanner="scanner"):
    """Estimate mean within-person log deviations with equal participant weights.

    Require exactly one training observation per participant and scanner.
    Age, sex, outcomes and held-out images never enter the fit. A scanner
    code must identify an unchanged acquisition protocol.
    """
    if isinstance(features, str):
        raise ValueError("Pass feature names as a sequence")
    columns = tuple(features)
    if not columns or len(set((subject, scanner, *columns))) != len(columns) + 2:
        raise ValueError("Expected distinct feature and identifier columns")
    x = _read(frame, columns, subject, scanner)
    people, machines = frame[subject], frame[scanner]
    if machines.nunique() < 2:
        raise ValueError("Calibration requires at least two scanners")
    if (frame.duplicated([subject, scanner]).any() or
            len(frame) != people.nunique() * machines.nunique()):
        raise ValueError("Require one scan per participant and scanner in the training panel")
    logs = pd.DataFrame(np.log(x), columns=columns)
    residual = logs - logs.groupby(people.to_numpy(), sort=False).transform("mean")
    shifts = residual.groupby(machines.to_numpy(), sort=False).mean()
    shifts.index.name = scanner
    return ScannerOffsets(shifts, frozenset(people), subject, scanner)
