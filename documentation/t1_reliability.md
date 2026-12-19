# T1 quality review and estimated intracranial volume in PIE

[Study results](t1_review_validation.md) · [Preregistered validation](preregistration_t1_review.md) · [Exploratory scanner audit](etiv_scanner_audit.md)

Use these tools to decide which adult research images need a closer look. They do not change PIE's manifest, regional volumes, head-size covariate, visual decisions or inclusion rules. Every inspection is optional. Keep participant records, images, fitted models and private review lists in the approved workspace.

## Which question does each check answer?

| Question | PIE entry point | Interpretation |
|---|---|---|
| Does a native T1 show characteristics of motion? | `t1_reliability.t1_sharpness` and `fit_t1_review` | A locally calibrated relative score for individual scans. Requires paired still and motion training data. |
| Did the segmentation and registration complete, and does the mask line up with the atlas? | `t1_review.review_t1_folder` | A completeness check and a candidate geometric warning. Gross misalignment deserves inspection even if the pipeline succeeded. |
| Are the measurements inconsistent across an adult's visits? | `t1_reliability.etiv_consistency` and `t1_visits.review_etiv_visits` | One or more scans merit comparison. Agreement across visits cannot establish accuracy. |
| Are cross-scanner differences reproducible? | `etiv_audit.etiv_scanner_audit` | A held-out scanner diagnostic for balanced travelling panels. The output is aggregate only. |

## 1. Check single-scan image quality

From a PIE imaging environment, obtain the uncalibrated image measurements or inspect a processed directory. The latter requires the corresponding FreeSurfer MNI305 mask from the same installation used for processing.

```bash
python -m pie.imaging.t1_review --image "$T1"
python -m pie.imaging.t1_review --folder "$SUBJECT_DIR"
```

The native method uses a single 3D structural T1 with voxel size 0.6 to 1.4 mm and adequate field of view. It reorients to canonical axes, estimates the foreground centre, moves 12 mm superiorly and measures a fixed ellipsoid with radii 53, 63 and 46 mm. It compares gradients at native and smoothed scales, edge concentration and directional variation, local intensity variation, histogram shape and focus. This approximate central region is sensitive to positioning and coverage. The reported 12 features are PIE definitions. They cannot be interpreted as physical displacement or substituted for MRIQC fields.

```python
from dataclasses import asdict
import pandas as pd
from pie.imaging.t1_reliability import t1_sharpness, fit_t1_review

def measures(rows):
    # rows contains local T1 paths, stable participant codes and a protocol label.
    values = [asdict(t1_sharpness(path)) for path in rows["path"]]
    return pd.concat([rows.reset_index(drop=True), pd.DataFrame(values)], axis=1)

# Calibration has one motion=0 and one motion=1 scan per person.
model = fit_t1_review(measures(calibration))
review = model.apply(measures(unseen))  # motion_score, motion_review
```

Use at least 20 paired calibration participants, one still and one instructed-motion acquisition each, with `sub`, `protocol` and binary `motion` columns. The study used 48 pairs. Use stable, unique participant identifiers across all tables and distinguish scanners, sequences, reconstruction versions and preprocessing in the protocol field. PIE enforces the supplied labels. Verify their provenance first.

PIE standardizes from calibration observations, fits an L2 logistic model with C = 1 and places the review boundary at the 95th percentile of the calibration still scores. The decision function ranks images. It is not a probability of reader rejection. The method accepts one new scan at a time and rejects overlap with training people or a different protocol label. For published MRIQC measurements pass `source="mriqc"` with the 13 fields in `t1_reliability.MRIQC`. Neither calibration is distributed here. Without suitable calibration data, report raw measures and use visual inspection.

## 2. Check segmentation and estimated intracranial volume

PIE's automated segmentation check requires all 15 named volumes to be finite and positive and BrainSegVol to be at least 700,000 mm³. The registration must pass FreeSurfer's automated failure detection (AFD) and yield positive finite eTIV. This estimate in mm³ is 1,948,106 divided by the determinant of the linear part of the Talairach affine. The candidate diagnostic compares the transformed FastSurfer mask with the FreeSurfer MNI305 reference at 2 mm, using scanner RAS coordinates and nearest-neighbour sampling. It verifies agreement of the affine estimate with PIE. Inspect the original image, tissue boundaries and registered mask if flagged.

* `complete` requires automated segmentation, a valid eTIV and an available atlas comparison. It can be true alongside `review`.
* `review` is true when incomplete or when more than 8% of the transformed mask lies outside the reference, coverage of the reference is below 80%, or the Dice coefficient is below 0.88. These cutoffs are experimental.
* A passing geometric check cannot rule out small scale errors. Brain mask volume changes with anatomy and segmentation. It is unsuitable as a replacement for eTIV.

## 3. Compare repeated adult measurements

```python
from pie.imaging.t1_reliability import etiv_consistency
from pie.imaging.t1_visits import review_etiv_visits

check = etiv_consistency([1500000, 1510000, 1750000])
assert check.status == "isolated" and check.review_indices == (2,)
review_list = review_etiv_visits(idp_table)  # PATNO, IMAGEID, raw eTIV
```

```bash
umask 077
python -m pie.imaging.t1_visits "$IDP_TABLE" "$NEW_PRIVATE_REVIEW_CSV"
```

Supply the one-row-per-scan table from `build_idp_table` and use the raw `eTIV` column. For different identifiers use `--subject` and `--scan`. Avoid the assembled `tiv_mm3` column because it may combine different sources. Duplicated scans within person are rejected. The separate file is created once, preserves row order and gives status, review indicator, valid and missing counts and fractional spread. Invalid, zero or missing eTIV warrants review. Compare only valid scans and check missing counts before interpreting agreement.

Spread is maximum divided by minimum, minus one. A single valid visit is unassessed. Spreads up to 3% are labelled stable, over 3% through 10% intermediate, and over 10% discordant. A discordant pair goes to review together. With at least three visits, a single candidate can be isolated if all the others agree within 5% and it differs from their median by more than 10%. Otherwise review all discordant visits. An isolated status describes the group. Only `etiv_review` identifies the affected rows.

These thresholds are triage conventions. They cannot detect a reproducible error shared by all visits. Consider developmental change, surgery, disease course, interval, scanner changes and image quality during adjudication. Keep repeat-based information out of baseline predictors and prospective validation folds. Define any eventual exclusion or adjustment before testing its effects.

## 4. Diagnose site differences in a balanced panel

```python
from pie.imaging.etiv_audit import etiv_scanner_audit

report = etiv_scanner_audit(travellers)  # sub, scanner, eTIV, optional qc_pass
```

Use one verified observation per person and scanner, at least three complete people and two stable acquisition protocols. Any failed QC row in a supplied `qc_pass` column blocks the comparison. PIE estimates paired log offsets on the other participants and evaluates all held-out scans. The summary compares pooled within-person log variation and individual ranges before and after hypothetical calibration. Every permutation refits the offsets. Scanner identifiers may proxy acquisition order or time. A lower spread alone cannot establish that corrected values are closer to anatomical truth.

## Why the checks are separate

* [Reuter et al.](https://pubmed.ncbi.nlm.nih.gov/25498430/) showed that movement can alter apparent grey matter volume and thickness. A successful label check can coexist with biased measurements. [Natural head movement and image sharpness](https://pubmed.ncbi.nlm.nih.gov/29393987/) and [agreement with radiological assessments](https://doi.org/10.1007/s10334-025-01266-y) support using edge features and testing the effects of preprocessing. PIE's combined score needs its own evaluation.
* [MRIQC's quality metrics](https://mriqc.readthedocs.io/en/latest/iqms/t1w.html) quantify several overlapping artefacts. [Esteban et al.](https://pubmed.ncbi.nlm.nih.gov/28945803/) evaluated performance across unseen sites. Local calibration and a split by person address patient leakage. Generalization to an unseen centre remains a separate question.
* [FreeSurfer's eTIV method](https://freesurfer.net/fswiki/eTIV) depends on global alignment. [An evaluation against manual outlines](https://doi.org/10.1186/s41747-018-0055-4) found residual dependence on brain volume. [Automated registration review](https://pubmed.ncbi.nlm.nih.gov/34753079/) supports inspecting registration quality separately. The specific overlap thresholds used here come from PIE development work.
* A follow-up accuracy study should compare eTIV and a segmentation-derived alternative such as [FreeSurfer sbTIV](https://surfer.nmr.mgh.harvard.edu/fswiki/sbTIV) against independent intracranial outlines, with blinded readers, repeated acquisitions and analyses stratified by scanner. Include signed bias and agreement limits. A second automated estimator cannot serve as anatomical truth on its own.
