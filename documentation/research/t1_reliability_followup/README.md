# PIE T1 reliability and clinical motion studies

The [prior clinical T1 study](../../clinical_t1_validation.md) found small manual volume errors and a poorly transferring motion cutoff. These follow-ups ask whether estimates remain stable across visits and scanners, and whether a clinical review threshold works after separate calibration.

[ICV protocol](icv_protocol.md) · [Motion protocol](motion_protocol.md) · [Registration history](history.txt)

[Volume results](volume_results.md) · [Clinical results](clinical_results.md) · [Methods](methods.md) · [Replay](replay.md)

**Decisions.** Robust SynthSeg met both technical stability criteria. Clinical motion sensitivity failed after separate calibration. PIE keeps its existing defaults and manual review remains necessary.

The [registration history](history.txt) is an export from a separate local Git repository. Its revision IDs do not refer to this public repository. The local records document the order of analysis decisions without an independently certified timestamp. This page summarizes those records. The original protocols, study scripts, aggregate results and [replay checksums](replay.md) are included here. Participant data, fitted models and operational logs remain private.

## What the studies establish

| Test | Evidence | Limit |
|---|---|---|
| Repeat visits | Median absolute difference of 0.13% between visits on the same scanner, 9 adults | Repeatability alone cannot establish anatomical accuracy. |
| Three scanners | Median range of 1.80% across systems, 20 adults | The selected Siemens protocol averaged 22.3 mL above Philips. Protocols are not interchangeable. |
| Separately calibrated 2D motion review | 6 of 64 affected scans flagged and 64 of 64 references cleared | The score ranked all 64 matched pairs correctly but missed 39 of 45 severely affected acquisitions. The held-out patients came from the same hospital. |

## Study log

Times refer to 18 December 2026, Eastern time. The [ON-Harmony cohort](https://www.nature.com/articles/s41597-025-04822-2) had previously been used for other measures in PIE. This was the first SynthSeg evaluation on these images. All 343 entries in the input manifest and the original model files were checked. CPU processing was chosen before registration following a synthetic phantom test.
- **22:34** Registered the repeat and cross-scanner endpoints. The roster contains 74 unique T1 images. The 18 repeat and 60 travel observations overlap by four. Frozen assignments keep all acquisitions of each person together.
- **22:35** Locked the collection code, environments, comparator and input digests. Began inference on the two fixed groups at 22:35 and 22:38 after verifying the input and model checksums. Every scan of a person stayed in the same group.
- Examined the [clinical archive](https://doi.org/10.6084/m9.figshare.30978316.v2) directory and reader file schemas without revealing severity values. Two-dimensional unenhanced images offer a separate patient sample. Forty-five identifiers coincide with 3D participant names. Four more carry ambiguous runs or visits. The remaining 204 patients provide matched sets of sparse 2D slices.
- **22:38** Registered the two-dimensional fitting, calibration and test partitions, the secondary 3D reanalysis and the severity summaries before 2D image acquisition. Prior 3D cohorts remain development data.
- **22:39** Locked the 204-person partition and acquisition code, then began retrieving the 2,576 slice files in verified groups. Input headers confirmed singleton through-plane dimensions. The in-plane metric never uses slice thickness.
- **22:41** All 74 acquisitions matched the historical eTIV index. Locked the volume scorer and five synthetic tests during inference. Tests cover a reference ICC example, stratified draws, signed differences, missing values, and the decision boundaries.
- **22:45** Ten synthetic tests passed across the two studies. The clinical replay checked that inverting every test role before prediction leaves the prediction digest unchanged. It also verified rejection of a changed input, failure on overlapping identities, and the boundary of 29 references for the specified tolerance.
- **22:47** All 189 tests across 22 modules passed after setting the required FastSurfer source path. The earlier run had an import error. No scoring code changed.
- **22:59** Locked all 2,576 slice hashes and completed feature extraction. The 408 acquisitions were complete and had no duplicate slice digests. Exactly 80 patient pairs were used for fitting. Only the 60 independent calibration references determined the new 2D cutoff.
- **23:00** Recorded the fitted coefficients and thresholds, then locked 128 unseen 2D predictions and the predictions for the two 3D development analyses. Retrieved and hashed the rating tables after the prediction lock. No rating was missing in any scoring panel.
- **23:01** The registered primary motion test failed. The new 2D cutoff detected 6 of 64 affected scans and correctly cleared 64 of 64 references. The original scores and every reader count, calibration rank, exact test and interval were checked by a separate calculation. No test-set adjustment or adoption.
- **Post hoc, after scoring**. A useful diagnostic is the maximum possible empirical sensitivity at ≥90% specificity and maximum possible specificity at ≥80% sensitivity with the fixed direction of each score. Compute only these attainable counts for the three evaluated panels. This uses test labels and is optimistic. Return no candidate thresholds, do not change any predictions and do not make a second validation decision.
- **23:02** The retrospective diagnostic found that no single threshold on the fixed scores can meet both operating requirements on any of these panels. The 2D ceiling was 38/64 detections while maintaining at least 90% specificity. Two new synthetic tests compare the implementation with direct enumeration and ensure that tied scores cannot be separated. [Full motion results](clinical_results.md).
- **23:05** All 191 tests across 23 modules passed, including two new checks of the retrospective calculation. Eight warnings came from multiprocessing and DIPY tests.
- **23:06** Recorded the first group of 37 volume estimates before comparison.
- **23:11** Verified the remaining 37 measurements. Verified both sets of inputs, model files, code and the two complete measurement records. Recorded both hashes in local commit `2d08942` before comparison. No scan needed a retry and none was excluded.
- **23:12** Recorded [both passing technical results](volume_results.md) in `2f611e9`. The median spread was 0.13% on repeat visits and 1.80% across scanners. The Siemens protocol averaged 22.3 mL higher than Philips. The matched comparison with historical eTIV was descriptive.
- Independently recalculated the volume summaries, confidence intervals, agreement statistics and paired contrasts. Replaying the two scorers with the locked inputs reproduced both aggregate JSON files byte for byte.
