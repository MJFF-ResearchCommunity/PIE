# Clinical calibration results

**The prespecified primary cutoff failed.** On the held-out 2D T1 sample, PIE detected 6 of 64 motion acquisitions and left all 64 reference acquisitions unflagged. The missed cases included 39 of 45 acquisitions with severe reader grades. No threshold from this experiment is enabled in the processing pipeline.

[Protocol](motion_protocol.md) · [Methods and citations](methods.md) · [Aggregate results](motion_results.json) · [Retrospective check](motion_posthoc.json) · [Study log](README.md)

## What was new

[Ma and colleagues](https://www.nature.com/articles/s41597-026-08395-6) released naturally occurring motion and paired repeat acquisitions from clinical practice. Our previous analysis used the 3D T1 images. This study developed a separate, in-plane score for **2D noncontrast T1** and excluded every identifier shared with the 3D release. Of 253 candidate people, 45 shared a 3D identifier and four more had ambiguous repeated sessions or runs. All 2,576 selected slices from 204 patients passed integrity checks. These formed 408 acquisitions. Each patient contributed one affected and one reference acquisition.

There were 80 people for model fitting, 60 different people for threshold calibration and another 64 for the held-out test. One score per acquisition was computed without features from the paired scan. No clinical rating took part in fitting, calibration or prediction. The acquisition code could see the filename roles. The model could not. Predictions were fixed before joining the 2D test acquisition roles and severity ratings. This is an independent patient split within one hospital dataset. It cannot establish transport to a new site, a general-purpose motion detector or an automatic clinical rejection rule.

## Primary result

The 59th ascending score of 60 independent reference acquisitions set the cutoff at 5.37444 in the locked model's decision units. The comparison rule used the empirical 95th percentile of fitting reference scores, 0.89687. Values are rounded for reporting. The deployed library does not hard-code the study thresholds.

| End point | Observed | Exact 95% interval | Decision criterion |
|---|---:|---:|---|
| Affected scans flagged | 6/64 (9.4%) | 3.5% to 19.3% | Failed ≥80% |
| Reference scans cleared | 64/64 (100%) | 94.4% to 100% | Passed ≥90% |
| Affected acquisition ranked higher | 64/64 (100%) | 94.4% to 100% | Passed one-sided sign test, p = 5.42 × 10⁻²⁰ |
| Complete pairs | 64/64 | — | Complete |

The scan AUROC was 0.885 (95% paired bootstrap interval 0.839 to 0.929). There were no ties. The comparator flagged 41 affected scans and seven reference scans. The calibrated rule avoided all seven false referrals at the cost of 35 fewer detected acquisitions. Sensitivity fell 54.7 percentage points. Specificity rose 10.9 points.

A perfectly ordered set of pairs can still have substantial overlap across patients. For example, an affected acquisition can be worse than its own repeat but score below the reference from another patient. The small calibration sample and the requirement to bound false referrals led to a conservative threshold. Meeting a specificity target cannot ensure that readers see a useful fraction of the affected scans.

## 3D development panels

The prior 3D image scores are unchanged. The contrast-enhanced split reuses data from the original failure. In the 18-person noncontrast panel the calibrated rule is undefined because there are fewer than 29 independent reference scans. Only the prespecified leave-one-person-out maximum-reference stress test is shown. These folds share observations, so the fold flag rates have no binomial intervals.

| Panel | Reference calibration | New sensitivity | New specificity | Previous sensitivity | Previous specificity |
|---|---|---:|---:|---:|---:|
| 3D with contrast, 60 assessed | Separate 60 references, threshold 13.46952 | 2/60 (3.3%) | 59/60 (98.3%) | 28/60 (46.7%) | 48/60 (80.0%) |
| 3D without contrast, 18 assessed | Other 17 references per fold | 3/18 (16.7%) | 17/18 (94.4%) | 14/18 (77.8%) | 8/18 (44.4%) |

On the contrast-enhanced panel the exact sensitivity interval was 0.4% to 11.5% and the specificity interval was 91.1% to 100%. The changed rule removed 26 true referrals and 11 false referrals. Within-patient ordering was correct for 50/60 (83.3%) and the AUROC was 0.766 (0.694 to 0.835). On noncontrast 3D it removed 11 true and nine false referrals. Ordering remained 16/18 (88.9%), AUROC 0.753 (0.648 to 0.877). No affected or reference scan newly crossed upward on any of the three panels.

## Reader grades

Counts show flagged acquisitions divided by the number at that grade. The worst released slice grade defined the 2D acquisition grade. These grades come from the same source as the pairs. They are a separate annotation and do not establish the need for a rescan.

| Panel | Reference, none or minimal | Affected, mild | Affected, severe |
|---|---:|---:|---:|
| 2D without contrast | 0/64 | 0/19 | 6/45 |
| 3D with contrast | 1/60 | 0/12 | 2/48 |
| 3D without contrast, exploratory | 1/18 | 0/9 | 3/9 |

There were no unknown ratings, affected acquisitions with a minimal grade or references with a mild or severe grade. Severe grades were common in this enriched selection. That distribution cannot be used to estimate motion prevalence in unselected practice.

## Post hoc diagnostic

After preserving the primary failure, we checked whether **any single threshold** on these fixed scores could reach the two required rates. The separate `pie.imaging.threshold_audit.empirical_review_limits` function examines all attainable decisions while keeping equal scores together. It deliberately returns no threshold. This analysis uses the test labels and provides an optimistic bound on these observations only.

| Panel | Most motion cases detectable with ≥90% specificity | Most references clearable with ≥80% sensitivity |
|---|---:|---:|
| 2D without contrast | 38/64 (59.4%) | 52/64 (81.3%) |
| 3D with contrast | 20/60 (33.3%) | 39/60 (65.0%) |
| 3D without contrast | 10/18 (55.6%) | 7/18 (38.9%) |

No panel could meet both targets at once. Improving only the cutoff cannot solve the overlap observed here. The next research question is whether a more informative acquisition-specific score, or a paired comparison in settings where a repeat already exists, can generalize to a prospectively held-out hospital. Preserve these cohorts as development evidence. Do not select a new cutoff on the demonstrated test sets.

## Verification

The full fitting procedure was independently reconstructed from the locked features. Direct binomial sums reproduced the calibration ranks and sign probabilities. Exact intervals from beta quantiles and a second, rank-sum implementation of the 10,000 participant bootstrap draws agreed. Rejoining the reader files independently reproduced all denominators and flag counts. The unchanged decision remains a failed clinical threshold.
