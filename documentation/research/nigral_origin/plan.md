# Does local directional structure extend into the predicted substantia nigra?

22 December 2026 UTC. Prospective local analysis on reused data. The earlier [angular screen](../directional_quality/README.md) and [coordinate study](../coordinate_transfer/README.md) tested voxels with at least 95% predicted **outside** fraction. Earlier results, coverage limits, [noise findings](../noise_variability/README.md) and [anatomical transfer failures](../nigral_transfer/README.md) are known. No outcomes for this spatial test or its new simulations have been computed. No independent registration timestamp, independent human cohort or induced rotation. Do not change production models.

## Frozen inputs

Use the registered [anatomical repeat inputs](../anatomical_repeats/methods.md). Verify all identities, roster and digests. All sides and both observations are mandatory for a person's endpoint. Never substitute a hemisphere or pool people from separate panels.

| Data | SHA-256 |
| --- | --- |
| ds006072 later_inputs.json, 7 people × 2 visits, shared T1 | bad51ce1f940e75b1ae90d818be42447004b3754538696c0941ae6d1a11ed0ba |
| ds004712 scanner_inputs.json, 20 people × 2 scanners, separate T1 | fb2b7620753fd4fb7ffc485e0779857d37c7925fd41cb59544d9e0129c1eed4e |
| Ruijin validation archive, 100 manual whole-nigra labels | 1cb1b86730883ef20648ca3463816b3b3a56c3beddac72eb006f349eed2415ea |
| Frozen T1 and T1 plus QSM predictions | dff88a528fa5079759a2c8954e03056c52192b51e7eb7b600b62a151dac1c8cd |

## A. Where is the previously tested kind of directional contrast strongest?

Keep the 7 × 7 × 5 neighborhood on each side. Use the original anatomical predictions and physical mixture prior with no adjustment from DWI. Integrate posterior, remainder and outside. The posterior region is defined geometrically. Normalize each signal by its median b0. Primary shell is the highest available (1,500 or 2,000 s/mm²). Report the lower shell (500 or 1,000) as sensitivity. Rotate corrected FSL image vectors to anatomical RAS using the recorded affine and registration. Fit a centered symmetric quadratic to each voxel's normalized shell using ordinary least squares in the five-dimensional trace-free space. Use the full shell to learn the exterior mode and odd/even directions separately to measure power. Require rank five for each fit.

In acquisition A, subtract the exterior mean within each acquired plane and learn the first right singular vector of those exterior angular coefficients. Record its proportion of squared singular values. In B, project each voxel's two independently fitted halves onto A's mode and multiply their scores. This cross-product avoids squaring the same noisy fit and can be negative. Do not subtract a local exterior mean at the point of measuring power. Doing so could create apparent directionality in an isotropic interior. Repeat reversing A and B. Also measure all angular power with the full dot product between halves. No spatial pairing or adaptive shifts. Axial sign and the arbitrary SVD sign cancel.

Average powers by predicted whole-nigra occupancy in three disjoint zones. Exterior ≤5% requires 24 voxels, interface 20–60% and core ≥80% require three each. Leave gaps. Report support failures and counts by zone. Primary paired endpoint is core minus exterior power for the transferred mode. Average over both acquisitions and sides per person. Require ≥90% complete people, positive median exterior power, and a whole-person 95% interval strictly on one side of zero for the difference to call enrichment or attenuation. Require agreement in both panels. This describes a spatial gradient only. Test a negative control by independently permuting the directions within each acquisition and side, common to all voxels (seed 20261223). Report all outcomes, including the mode share and total power. Only the high shell is primary.

## B. Is there a distinct, repeatable posterior signal after accounting for the surroundings?

Fit the per-voxel full-shell angular coefficients by linear unmixing with six spatial columns. Use posterior and remaining nigral fractions, exterior fraction and exterior times each centered coordinate. Require full rank and posterior weight norm ≤1. In each transfer direction, remove the first two right singular vectors of the **uncentered** exterior angular coefficients in the training scan from both scans' estimated posterior vectors. Compute their dot product. Symmetrize over transfer directions and average sides. Report the same estimate without projection, and after removing one mode. Squared coefficient units throughout are fractions of b0 squared in the Frobenius metric. This detector cannot recover a tissue vector lying in the rejected subspace.

Check spatial specificity by repeating the same calculation with the masks translated by ±3 mm on each of the three anatomical axes, holding the data and region of sampling fixed. Recompute occupancy, exterior and unmixing at each location. All six shifts on both sides must be evaluable for the comparison. Compare actual score with the mean of shifted scores per person. These are displaced controls with potential overlap. A high score alone is insufficient.

A candidate repeatable posterior-specific pattern requires ≥90% coverage, two-mode score median ≥0.0016 (a 0.04 b0 coefficient norm if fully reproducible), lower 95% limits above zero for both score and paired spatial advantage, and shuffled median below 0.0016. Require both panels and the simulation safeguards. These are engineering thresholds. Report number above threshold and any leakage failures. Directional specificity, head versus scanner coordinates and cell identity are different questions.

## C. Can a controlled neighbor fool the test?

Before human scoring, run software controls for angular recovery, rotation, invariance to scaling, signed power, leakage, missing support and repeated outcomes. Use all 100 Ruijin validation cases, both sides and two new acquisitions per side from the existing anatomical phantom generator (case index offset 50000). Use the existing independent 256-point manual rendering with displacement, local distortion and blur. The simulated posterior is the part of each manual mask behind its median y plane. The synthetic neighboring band occupies unlabeled tissue outside it. Test frozen T1, T1 plus QSM and a correctly registered manual start. Use each start's native 245 rows with common noise on shared voxels.

Use 60 random unit directions and one normalized high shell with isotropic baseline response 0.36, independent Gaussian errors of SD 0.025 and independent acquisition schedules. Seed 20261224. Use fixed per-case and side random unit axes across repeats. An axis defines a unit Frobenius trace-free tensor. Add coefficient norm 0.12 times manual posterior occupancy for target and 0.22 times rendered band fraction for neighbor. Test blank, target alone, neighbor alone and both. Add an adversarial exterior condition with three different exterior orientations (split the band into the two existing x halves and include the other exterior tissue, coefficient 0.22 for each). Report how often a repeat score crosses 0.0016 after zero, one and two modes removed. If an acquisition artifact has the same spatial and directional form as the target, any positive result is equally compatible by construction.

Require ≥90/100 complete T1 cases and ≥80/100 detections for target alone and both. Permit ≤5/100 calls for **each** blank and exterior-only scenario after two modes removed. Compare other anatomical inputs descriptively. No retuning. A failed safeguard prohibits assignment to nigral tissue even with repeatable human scores. These simulations do not reproduce all acquisition physics.

## Reporting

Use medians across people or anatomical cases. Human intervals are percentile intervals (10,000 whole-person resamples, seed 20261225). Summarize available endpoints with their denominators. Different sensitivity analyses do not replace a failed primary criterion. Report all technical exceptions, controls and post-registration changes. Keep individual observations and correspondence private. Release aggregate results and software only.
