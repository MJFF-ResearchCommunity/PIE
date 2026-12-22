# Between-acquisition noise and directional tissue contrast

22 December 2026. [Analysis plan](plan.md) · [Secondary plan](scale.md) · [Methods and reproduction](methods.md) · [Previous acquisition study](../human_acquisition/README.md)

**Noise in reconstruction units varied substantially. Relative signal quality was much more stable within a session.** A spatial calibration predicted withheld regions of noise-only images accurately. Neither estimator derived from diffusion images predicted signal-to-noise ratio (SNR) better than protocol and acquisition position alone. PIE therefore keeps its existing tissue fitting and decision thresholds unchanged.

This is a development study using one participant from [MASSIVE](https://www.massive-data.org/), a [water phantom](https://doi.org/10.5281/zenodo.2483105) and simulations. The two plans were recorded locally before their respective analyses. The second was motivated by the first. Neither is independently timestamped. Prior pooled analyses had used these data. A single person's repeated measurements cannot establish cross-scanner or patient-level performance.

## Changes across diffusion blocks

All 8,000 acquisition positions matched the nominal schedules within the prespecified tolerance. Each of 18 sessions had four blocks. The [original acquisition report](https://doi.org/10.1002/mrm.26259) describes a matched noise measurement after each block. The published SNR uses a whole-brain signal and noise measurement. To approximate the denominator in image units, PIE divided its own first baseline (b0) foreground mean by that volume's published SNR. Across blocks, the median within-block coefficient of variation (CV) of these ratios across b0 volumes was 1.81%, below the 5% limit.

| Measure | Position 1 | 2 | 3 | 4 | Median within-session range / median | Median paired change, 1 to 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First b0 signal | 340.27 | 452.24 | 420.31 | 451.37 | 24.28% | +26.91% |
| Approximate noise in image units | 9.16 | 11.85 | 11.48 | 11.55 | 23.31% | +26.56% |
| Published block median b0 SNR | 38.30 | 38.58 | 37.55 | 38.25 | 3.28% | +0.06% |

The first four columns are medians by position. The last column uses paired changes within each session. The approximate noise index had 7.10 times the relative range of SNR. The first b0 mean and index had Spearman correlations of 0.897 overall and 0.939 within sessions. They share a numerator. Common intensity scaling is a plausible explanation, and these data cannot separate scaling, reconstruction, subject effects and physical scanner noise.

The CV of session medians was 6.79% for SNR and 5.89% for the index. The median session SNR increased from 34.575 in sessions 1–8 to 39.050 in sessions 9–18 (+12.94%). Acquisition settings changed, including bandwidth. The comparison cannot establish a drift over time.

### Do the noise estimates track the approximate index?

| Candidate | Spearman overall | After log centering within session | Both ≥ 0.70 |
| --- | ---: | ---: | --- |
| Raw map in corresponding stack position | 0.853 | 0.867 | Yes |
| Differences between b0 images | 0.812 | 0.767 | Yes |
| Local covariance spectrum | 0.686 | 0.713 | No |

All rows cover 72 blocks. The first comparison tested one ordering. The release inspected did not provide a verified per-map key. Strong correlation cannot authenticate the ordering, and no matching search was conducted. The other two estimates use the block's diffusion data. The comparison is an association check with overlapping inputs.

### Does a new session benefit?

The [secondary analysis](scale.md) held out an entire session at a time. The reference is the geometric mean target from the other sessions in the same protocol group and block position. For SNR, each candidate divides the block's median foreground signal by its estimated noise and applies a calibration learned only on those other sessions. An auxiliary check predicts the image-unit noise index directly. The table gives pooled median absolute relative error and adaptive prediction ranks across 72 held-out blocks.

| Target | Candidate | Reference error | Candidate error | Sessions improved | Overall / within rank | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Published SNR | b0 differences | 1.18% | 5.03% | 1/18 | 0.562 / 0.066 | Fail |
| Published SNR | Spectrum | 1.18% | 2.72% | 4/18 | 0.709 / 0.166 | Fail |
| Image-unit index | b0 differences | 4.40% | 5.24% | 9/18 | 0.792 / 0.807 | Fail |
| Image-unit index | Spectrum | 4.40% | 2.51% | 12/18 | 0.928 / 0.916 | Fail |

The spectrum reduced image-unit error by 43% but improved only 12 of the required 14 sessions. Both relative estimates lost accuracy. An estimator that ranks image intensities well could still mislead tissue fitting if interpreted as a change in relative noise. No noise correction was transferred to the free-water estimator.

## Can the same noise image calibrate a withheld region?

In each noise-only image, PIE estimated a shared scale from one group of patches and predicted the complementary group. Every image was excluded from its own spatial template. There were 27 central patches per image. The normalized series represents the same acquisition set.

| Measurement | Raw | Normalized |
| --- | ---: | ---: |
| Acquisitions | 72 | 72 |
| Level CV | 13.47% | 6.92% |
| 10th / 50th / 90th percentiles | 6.035 / 7.952 / 8.618 | 36.721 / 38.180 / 43.199 |
| 90th / 10th percentile ratio | 1.428 | 1.176 |
| Odd / even stack medians | 6.508 / 8.141 | 37.824 / 38.509 |
| Spatial rank between centered odd/even profiles | 0.777 | 0.778 |
| Log variance by image / location / remainder | 93.01% / 1.01% / 5.98% | 76.16% / 3.45% / 20.39% |
| Fixed → adaptive median absolute relative error | 11.47% → 2.47% | 6.72% → 2.46% |
| Relative error reduction | 78.45% | 63.43% |
| Median of per-image errors | 11.00% → 2.54% | 6.71% → 2.51% |
| Center patch error | 13.15% → 2.24% | 6.97% → 2.22% |
| Root mean squared log error | 0.1459 → 0.0372 | 0.0780 → 0.0372 |
| Images improved | 72/72 | 72/72 |
| Middle slab withheld, median error | 11.53% → 2.29% | 6.83% → 2.30% |
| Middle slab, images improved | 71/72 | 70/72 |

Both splits passed in both representations. Odd/even differences describe the stack order only. Variance percentages concern log noise scales within these patches. They cannot quantify the fraction of nigral signal due to noise.

### Phantom replication

Six noise images per setting. The CV between the nine setting means was 31.47%. Columns headed fixed and adaptive give median absolute relative errors in percent on complementary patches. The two decisions apply the same criteria separately to that split and the held-out middle slab.

| Multiband / SENSE | CV % | Fixed % | Adaptive % | Images improved | Complementary | Slab |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| MB2 / 1 | 7.35 | 5.66 | 3.08 | 4/6 | Fail | Fail |
| MB2 / 2 | 6.93 | 5.63 | 2.75 | 4/6 | Fail | Pass |
| MB2 / 3 | 7.05 | 6.23 | 3.48 | 5/6 | Pass | Pass |
| MB3 / 1 | 6.95 | 5.72 | 2.81 | 6/6 | Pass | Fail |
| MB3 / 2 | 6.91 | 5.38 | 2.41 | 6/6 | Pass | Fail |
| MB3 / 3 | 7.15 | 5.61 | 2.93 | 6/6 | Pass | Pass |
| MBNO / 1 | 7.04 | 5.83 | 2.90 | 6/6 | Pass | Pass |
| MBNO / 2 | 6.80 | 5.81 | 2.80 | 4/6 | Fail | Pass |
| MBNO / 3 | 7.16 | 5.25 | 2.85 | 5/6 | Pass | Pass |

Six settings passed each split with different failures. In the three primary failures, only four images improved and at least five were required. The benefit varies with protocol and location.

## Could noise alone explain directional detections?

PIE used the 72 measured central scales in 20 paired trials each. With no directional pattern, the fixed calibration triggered 1/1,440 detections overall and 1/360 in the highest noise quartile. The adaptive and known scales triggered zero in both groups. All methods detected every simulated coherent pattern. The formal improvement rule passed by one decision, providing little evidence of practical benefit.

A scanner effect that produces exactly the same spatial and angular pattern would also pass every time by construction. This is an identifiability check, with one observation interpreted under two mechanisms. A directional detection cannot determine its own origin. A stronger test needs paired scans with verified head orientation changes, gradient order and matched noise measurements to test whether a pattern follows anatomy or remains fixed in acquisition coordinates.
