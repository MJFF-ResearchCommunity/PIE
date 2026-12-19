# SynthSeg intracranial volume across visits and scanners

**Both prespecified technical tests passed.** The median within-person difference between repeat visits was 0.13%. Across the three selected systems the median within-person range was 1.80%. The Siemens acquisition produced volumes averaging 22.3 mL higher than the Philips acquisition. A passing result still permits scanner-related bias.

[Protocol](icv_protocol.md) · [Methods and references](methods.md) · [Aggregate data](volume_results.json) · [Study log](README.md)

## Sample, separation and acquisition

The [ON-Harmony release](https://www.nature.com/articles/s41597-025-04822-2) contains adults scanned on different 3 T systems. We used all 20 people for cross-scanner comparisons and the nine who had six sessions on a single system for the repeat analysis. This population is separate from the earlier Utrecht manual-reference study. PIE had used ON-Harmony for earlier, different measurements. The original eTIV results were already known. No SynthSeg estimate on these images was examined before registration.

For repeat visits we used sessions 001 and 006 on each person's repeat system. The elapsed interval varies across participants. For cross-scanner assessment we used the first acquisitions on Philips Achieva, Siemens Prisma with the selected 32-channel coil and the Nottingham GE scanner, which changed from Discovery MR750 to Signa Premier across phases. The 18 repeat observations and 60 scanner observations share four images. They cannot be treated as 78 independent acquisitions or 29 separate participants.

All 74 unique T1 files passed source checksum checks. FreeSurfer 7.4.1 SynthSeg 2.0 robust returned valid full-image soft totals on all 74, with no missing cases, retries on participants or QC exclusions. Each subject stayed on a single CPU runtime for all conditions. The 37-measurement records for each worker were fixed before the estimates were compared. The program verified nonempty hard masks and consistency with the sum of component volumes. The complete paired historical eTIV comparator was available.

## Prespecified decisions

| Repeat criterion | Target | Observed |
|---|---:|---:|
| People with both visits | 9 | 9 |
| Median absolute symmetric difference | ≤1% | 0.131% |
| Upper end of median 95% interval | ≤2% | 0.291% |
| Absolute mean signed difference | ≤1% | 0.108% |
| Within 3% | 9 | 9 |

| Cross-scanner criterion | Target | Observed |
|---|---:|---:|
| Complete three-system panels | 20 | 20 |
| Median range relative to person mean | ≤3% | 1.803% |
| Upper end of median 95% interval | ≤5% | 1.970% |
| Within 5% | ≥18 | 20 |
| Maximum range | ≤10% | 2.498% |
| Largest absolute mean pair difference | ≤3% | 1.458% |

For two visits the percentage is the absolute difference divided by the midpoint. For three acquisitions it is the largest minus the smallest, divided by the person's mean. With three measurements there are more opportunities to observe a wider range. The contrast between these two study summaries cannot isolate a scanner effect from visit timing or number of measurements.

## Matched comparison with the historical head-size estimate

| Panel and method | Median spread (95% CI) | Maximum | Median CV | ICC(A,1) (95% CI) |
|---|---:|---:|---:|---:|
| Same scanner, SynthSeg | 0.131% (0.067 to 0.291) | 0.471% | 0.092% | 0.99977 (0.99936 to 0.99993) |
| Same scanner, eTIV | 0.426% (0.286 to 0.831) | 1.143% | 0.301% | 0.99800 (0.98849 to 0.99930) |
| Three scanners, SynthSeg | 1.803% (1.546 to 1.970) | 2.498% | 0.948% | 0.99324 (0.98607 to 0.99571) |
| Three scanners, eTIV | 5.642% (4.224 to 7.240) | 35.102% | 2.941% | 0.73023 (0.53328 to 0.87842) |

The within-person spread was lower with SynthSeg for 8/9 repeat participants and 19/20 travellers. The median of the paired changes was −0.327 percentage points on repeat visits (95% interval −0.546 to −0.001) and −4.033 points across scanners (−6.249 to −1.885). These are medians of individual changes. They can differ from subtraction of the panel medians. The comparator analysis was descriptive, without a prespecified superiority test. The earlier eTIV record and the default head-size adjustment were left unchanged.

## Direction and size of differences

The sign is second minus first. Limits of agreement are in mL and describe individual differences. They are imprecise in samples of this size. The measured offsets can include session timing, scanner corrections, protocol and coil differences.

| SynthSeg comparison | Mean signed % | Median absolute % | Mean mL | 95% limits, mL |
|---|---:|---:|---:|---:|
| First to last session | −0.108% | 0.131% | −1.68 | −8.24 to +4.89 |
| Philips to Siemens | +1.458% | 1.509% | +22.29 | +10.08 to +34.50 |
| Philips to GE | +0.143% | 0.726% | +2.50 | −22.14 to +27.14 |
| Siemens to GE | −1.315% | 1.252% | −19.79 | −45.79 to +6.21 |

Among ten people per phase the median and maximum three-scanner ranges were 1.36% and 1.97% in phase A, and 2.21% and 2.50% in phase B. Among ten people per runtime the corresponding values were 1.51% and 2.37% for worker 0, and 1.93% and 2.50% for worker 1. Different people ran on each worker. These summaries cannot establish a software difference. All four ICC summaries had 10,000 finite bootstrap draws. The aggregate JSON includes directional eTIV summaries and all secondary measures.

## Implications for PIE

The manual-annotation comparison and these stability tests support continued research use of the opt-in segmentation estimate. They do not establish performance in older clinical populations across scanners, interchangeability of scanner protocols or sensitivity to longitudinal disease effects. Before substituting this measure in existing normative or disease models, validate its repeatability on older participants, test the effect of scanner changes on the downstream estimates and refit any dependent calibration. Continue to record scanner and software provenance.

An independent calculation used raw locked totals, the historical session table and an alternative variance-components formula for ICC. It reproduced median and maximum spread, mean pair differences, limits of agreement, bootstrap intervals and paired contrasts. The clinical motion decision remains separate.
