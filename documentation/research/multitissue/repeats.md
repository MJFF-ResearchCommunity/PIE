# Multitissue joint estimation | local repeat plan

22 December 2026 UTC. Lock before implementing or fitting the new methods. All outcomes from the [previous repeat study](../anatomical_repeats/README.md) are known. These are secondary repeatability tests with independently registered inputs and no independent participants or human target ground truth. Do not pool cohorts or tune on repeat outcomes.

## Inputs

Use the exact two frozen panels of bilateral 7 × 7 × 5 neighborhoods with each scan's gradients, working units, anatomical raster, spatial mapping, native coordinates, eligibility and echo. Check all file digests and roster constraints. Recompute all three old measurement arms and verify against the previous locked records, including failures, before accepting results.

| Panel | Input manifest SHA-256 | Prior measurement SHA-256 |
| --- | --- | --- |
| Later visits | `bad51ce1f940e75b1ae90d818be42447004b3754538696c0941ae6d1a11ed0ba` | `49c876ca92d37b05ea62b7ee10a42437de83aa536ce174c22f79e68126e57e7c` |
| Nottingham scanners | `fb2b7620753fd4fb7ffc485e0779857d37c7925fd41cb59544d9e0129c1eed4e` | `977c74697c1de05420596b9e54c0737a4840ae30093d825dc07da8871e81dbb5` |

Use all 14 later visits of seven people in OpenNeuro ds006072, with shared T1 and independent diffusion registrations, seven b0s, 15 directions at 500 and 60 at 1,500 s/mm². Use all 40 ON-Harmony visits in ds004712, two scanners per person with separate T1 images and registrations, 50 directions at each of 1,000 and 2,000. Retain the previous motion, opposing phase, gradient and nominal b0 handling. The scans have different protocols and no matched manual posterior labels. Interpret the signal fraction at the recorded echo. No common-echo extrapolation.

## Decisions

Apply the [frozen algorithm and comparators](plan.md) separately per scan and hemisphere. For each new method estimate its working SD from 3.5% of the median local b0 of the training half. No visit sharing during measurement. Require both sides for an equally weighted visit fraction. Report paired availability, rejected sides, activated and capped folds, signal boundary hits, near-zero fractions (≤0.00001), median bilateral absolute and signed second-minus-first differences, absolute left and right discrepancies and the mean of absolute side discrepancies per person. Include descriptive single-measure absolute agreement ICC(A,1).

Maintain the previous reliability rule independently on each panel. All people must have both visits, median bilateral absolute discrepancy ≤3 points and upper 95% bound ≤5. Require the same for declaring stationary multitissue reliable. For a comparative gain require complete common pairs and positive lower 97.5% bounds for paired median absolute-error reductions versus all four comparators on both panels. Use complete people for each statistic with 10,000 paired bootstrap draws, resetting seed 2026122231. Report all missingness. No exclusions based on earlier fit quality. Distinguish reliability from validity. No changes to clinical behavior.
