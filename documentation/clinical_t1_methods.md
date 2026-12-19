# Clinical T1 validation guide

The two opt-in PIE modules answer different questions. The [study record](clinical_t1_validation.md) reports results. The [clinical motion plan](preregistration_clinical_t1.md), [manual volume plan](preregistration_manual_icv.md) and [input clarification](manual_icv_input_clarification.md) fix their scope. Neither module changes current pipeline defaults, previous study decisions, manual review or eligibility.

## Reviewing motion across protocols

An acquisition from a new scanner may give a high review score because of voxel spacing, reconstruction, sequence, contrast, interpolation or movement. [MRIQC's external-site study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5612458/) describes difficulties with unseen artefacts. A comparison of [motion metrics against radiological quality](https://doi.org/10.1007/s10334-025-01266-y) also shows why preprocessing matters. The earlier PIE result tested independent people on the same protocol. This experiment challenges both ranking and the decision boundary on a different release.

The external validation pathway in `pie.imaging.clinical_t1` puts the source and target on a common 1 mm grid, retaining the centre, field of view and native axes. It uses linear interpolation with nearest edge extension. The frozen 12 measurements are then taken from each scan independently. Physical harmonization does not eliminate effects of the original reconstruction or previous interpolation. Stable, study-specific identities remain essential for avoiding leakage.

```python
import pandas as pd
from pie.imaging.clinical_t1 import transfer_measures, audit_transfer, paired_transfer_summary
from pie.imaging.t1_reliability import fit_t1_review

def measure(frame):
    rows = pd.DataFrame([transfer_measures(p) for p in frame.path], index=frame.index)
    return frame.join(rows)

source = measure(calibration)       # sub, protocol, motion, path
target = measure(blinded_images)    # sub, protocol, path, key
model = fit_t1_review(source)
audit = audit_transfer(model, target, target_protocol="external-T1")
predictions = target[["key"]].join(audit)
# Freeze predictions before joining an independently held key.
pairs = assignments.merge(predictions, on="key", validate="1:1")
summary = paired_transfer_summary(pairs, expected=planned_people)
```

Use an explicit, distinct target protocol. Keep inputs, content hashes, image keys and fitted models private. Make sure people and images are disjoint before scoring. The audit bypasses the ordinary within-protocol restriction only in this explicitly named research interface. The deployed `model.apply` restriction is unchanged. An independent partition should never be used to tune the source threshold.

The paired table must have one reference (motion 0) and one affected scan (motion 1) for each person. Give missing scores and flags as missing values in the original rows. The primary statistic is the proportion for which the affected image scores higher. Ties count against this proportion. The sign test excludes ties. AUROC compares all affected and reference images, counting ties as one half. Its bootstrap resamples pairs and keeps both members. The threshold test asks whether an isolated image at that site could reliably trigger review. A high within-person ranking can coexist with an unusable single-image cutoff.

## Measuring intracranial contents

[FreeSurfer SynthSeg 2.0](https://surfer.nmr.mgh.harvard.edu/fswiki/SynthSeg) estimates intracranial volume by including CSF in the segmentation. [Billot et al.](https://doi.org/10.1073/pnas.2216399120) describe the robust method used here. This approach avoids using the scale of the T1-to-atlas registration as the sole source of head size. Earlier work found [residual association between affine eTIV and brain volume](https://doi.org/10.1186/s41747-018-0055-4). A different algorithm still needs an independent reference to assess anatomical bias.

```python
from pie.imaging.intracranial import run_synthseg_icv, compare_icv, icv_agreement

estimate = run_synthseg_icv(t1_file, new_private_directory, home=freesurfer_home,
                            python=isolated_python)
volume_mm3 = estimate.total_mm3
# Only after predictions are locked, and with the appropriate tracing definitions.
check = compare_icv(t1_file, reference_file, new_private_directory / "synthseg.nii.gz",
                    labels=range(1, 10), allowed=range(11))
# Each list below contains one observation per person in identical order.
report = icv_agreement(predictions_mm3, manual_mm3)
```

Use a private, new output folder per scan. A licensed installation and its original models are required. Omitting `python` invokes the FreeSurfer binary wrapper. An explicit Python path runs the installed script without changing it. The original `fastsurfer.synthseg` entry point is unchanged. The new path validates the exported soft total against all constituent non-background volumes, checks for an empty hard segmentation and rejects unsupported layouts. It retains the raw total separately from the hard-mask volume. Never count a parcellation and its parent cortex twice.

`compare_icv` requires an explicit manual label set, inputs and references on the same physical grid, and finite, integer, nonnegative segmentations. Millimetres are assumed for an unspecified NIfTI spatial unit. Confirm units from study documentation. The reference is computed on its own grid. The predicted hard labels are projected by affine coordinates only for Dice. The soft prediction stays in its original units. Label numbers have meaning only within a given annotation manual.

Positive signed error denotes overestimation. Median absolute percentage error measures typical disagreement. Lin's concordance penalizes both location and scale mismatch. Pearson correlation alone can be perfect for biased measurements. Limits of agreement describe individual differences, whereas a confidence interval measures uncertainty in a statistic. Report failures, larger errors and missing cases alongside averages. These methods measure agreement with a defined reference. They cannot establish repeatability, disease sensitivity or population-wide clinical accuracy.

## Data and access

The paired clinical data were provided by Kehang Ma, Ronghui Gao, Chunchao Xia, Qiyong Gong and Huaiqiang Sun, [Figshare v2](https://doi.org/10.6084/m9.figshare.30978316.v2), [Scientific Data](https://doi.org/10.1038/s41597-026-08395-6), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PIE selected 3D T1 pairs, resampled them and computed aggregate statistics. Distribution of the original images is unnecessary.

We acknowledge the contribution by the UMC Utrecht for the data on ‘MR Brain Segmentation Challenge 2018 Data’ (DOI 10.34894/E0U32Q) which has been downloaded from [DataverseNL](https://dataverse.nl/dataset.xhtml?persistentId=doi:10.34894/E0U32Q). The [access terms](https://assets-eu-01.kc-usercontent.com/546dd520-97db-01b7-154d-79bb6d950a2d/92fcc825-772f-4430-8ca3-6d42dac40974/Data_Access_License_UMC_Utrecht.pdf) restrict the data to confidential academic research, prohibit commercial use and require notification of results to the provider. Obtain access directly. Keep the data outside source control and public services.
