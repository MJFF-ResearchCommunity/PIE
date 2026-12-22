# Between-acquisition noise and directional tissue contrast

22 December 2026 UTC. Local prospective follow-up to the [acquisition checks](../human_acquisition/README.md). Prior pooled raw noise, split profiles and aggregate signal predictors are known. The release structure, header geometry, schedules and column types have been inspected. No between-map prediction, per-block SNR analysis, normalized noise comparison or new directional simulation has been computed at registration. This is development on reused data. No independent registry or population claim.

## Sources and units

Use [MASSIVE](https://www.massive-data.org/), one volunteer with 18 sessions and four diffusion blocks per session. Files identified by SHA-256 below. A map is an acquisition-level measurement. Patches and diffusion volumes do not count as participants. The second noise file is a different representation of measurements, not an independent replication. The NIfTI header lacks a per-map key. Never permute maps to maximize agreement or assume that stack position establishes time or a verified DWI match.

| Input | SHA-256 |
| --- | --- |
| noise.zip | f1a5f395743c6bff2bd8acdc2d8cc33e6b773d88e9334313f52784ffe5e58051 |
| DTIraw.zip | 67fb92781c245cf5c86fb8481b27906752f2ca8b1fe2ab897e15c6668ad5e68b |
| bmatfiles-all.zip | 2eb752332a4bc0d0bfad37d6f62d419a6035c766a69f82c5155c7430514bd22d |
| Supplemental.xls | 8aee29be987cba2edc38fa09bc64fbbcdcab3898557b5bcd235597b601c933b7 |
| Previous noise_records.json | 3ed90f8bc921f7fd23486d98dc3772bd8a59df31c859238d3b1587e91d3bd920 |
| [Acquired water phantom](https://doi.org/10.5281/zenodo.2483105) | a1a13f5d1aae063ceb5639e8e94b14a5fca267b1be9244c0d220e08fa2ac4264 |

## A. Can part of a noise map predict a separate region?

Primary series is all 72 raw RF-off maps. Repeat unchanged on 72 normalized maps. Require identical grids and finite nonnegative magnitudes. Recover local Rayleigh scale as sqrt(mean squared magnitude / 2) in the earlier 27 central patches, each 8 by 8 by 6. Use the geometric mean across patches as the acquisition level. Report sample CV, 10th and 90th percentiles, median, p90/p10, odd/even stack medians and the proportion of total log-scale variance due to acquisition, patch and their residual. Report spatial rank agreement for odd/even median profiles after removing each map's geometric mean. A parity effect is descriptive only.

Leave each image out. The frozen prediction for each patch is the geometric mean at that location across other images. The adaptive prediction multiplies it by the geometric mean ratio between observed and frozen noise in **other** patches of the same map. Use complementary checkerboard halves of the 3 by 3 by 3 grid and predict both halves. Do not use a patch to estimate its own scale factor. Report median absolute relative error over all held-out entries, median absolute error per image, count with lower error, error in the central patch and log RMSE. A useful shared effect requires raw level CV >= 5%, at least 25% relative reduction in pooled median error, lower error on at least 75% of maps and adaptive error <= 10%. Report a stricter sensitivity excluding the central x slab from calibration and predicting only that slab. Use identical cutoffs for normalized images. These are engineering criteria. No patient-level bootstrap.

Check the same computation separately within each of nine phantom protocols (six RF-off images per setting, no pooling between scanner settings) using 8 by 8 by 4 patches to leave a margin in z. Show within-setting CV range, all nine gate outcomes and between-setting CV of setting means. Check static and variable artificial noise and held-patch independence before interpreting the human maps. A static profile must not be called variable.

## B. What changes in the actual acquisition blocks?

Use all 8,000 published scan-order entries, sorted within each unique set number. Require 18 sessions, four phase/sign labels per session and agreement between the reported b-values and the corresponding imposed schedule (20 s/mm² tolerance). Translate sessions 1-8 to S1-S8 and 9-18 to G1-G10. Require finite positive SNR for b0 volumes. Calculate median published b0 SNR per set, median within-session range divided by median, CV of session medians and percent change of the median of these medians between the first eight and last ten sessions. Show the four within-session set positions and the first-to-last change separately. Their protocol and phase differences preclude causal interpretation as hardware drift.

Construct a second, approximate noise index by dividing the mean first-b0 signal inside the largest connected foreground component (Otsu threshold, one voxel erosion) by its published SNR. As a consistency check use the same mask for all b0 in that block and report the median within-block CV of the ratios. A within-block median CV above 5% makes signal-to-SNR reconstruction unresolved. This estimates effective noise in image units with a different mask from the authors. It cannot independently validate the RF-off acquisition.

Test exactly one candidate linkage, stack index i versus published set i. Compare raw map level to the approximate block index by Spearman rank overall and after removing session means in log units. Also compare available spectral and b0 difference predictors (medians of the prior 27 patch values) against the approximate block index. A useful descriptive association requires both correlations >= 0.70, all 72 sets and the ratio consistency check. Even a passing index association does not authenticate the mapping. If schedule verification fails, preserve direct published SNR summaries and withhold unsupported links. No alternative ordering search.

## C. Can noise variation trigger spurious directional tissue detection?

Use the existing PIE directional_contrast screen with threshold 1.25 unchanged. Model a local outside-tissue patch of 64 voxels with four b0 and 32 directions each for b = 500 and 1,500. For each raw RF-off map, use the measured central patch scale relative to the across-map geometric mean as the actual standard deviation. Set the noiseless baseline to 30, low shell to 21 and high shell to 12. Apply independent complex Gaussian noise and take magnitude. For each of 72 scales generate 20 trials (seed 20261222), both no directional source and a spatially varying coherent signal with opposite signs in the two voxel halves, cosine over directions with amplitudes 0.45 and 0.90 in the two shells. Reuse each realization across comparators. Include a nuisance control with an identical observed pattern produced by a spatially varying scanner effect. Directional evidence alone must not be described as proof of tissue identity.

Compare fixed scale 1, held-out checkerboard prediction of central noise, and known central noise. Report positive rate for null and signal, also in the highest noise quartile. The adaptive method must have <= 5% false positives and >= 90% signal detections overall and satisfy both limits in the high-noise subset. Demonstrated improvement additionally requires strictly fewer false positives with at most two percentage points loss of detection overall versus fixed. No tuning. If the same coherent artifact is detected, withhold anatomical attribution. These are mechanism tests under an explicit noise model, not validation of a nigral fraction.

## Reporting

Retain failed criteria, unavailable comparisons, technical exceptions and prospective amendments. Keep records with individual observations local. Release only aggregate results, verification code and the protocol. Do not change production weights or infer cross-scanner reliability from this study.
