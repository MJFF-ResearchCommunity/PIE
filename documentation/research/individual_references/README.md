# Individual nigral segmentation and resting-state reliability

[Study index](../README.md) · [Reproduction guide](reproduce.md)

Individual whole-nigra segmentation met the anatomical criteria on a single-center validation sample. Longer retained recordings improved connectivity reliability in a small repeated-scan cohort. Additional frame censoring failed to improve reliability in two separate datasets. All three analyses use existing research releases. Their local analysis plans preceded outcome scoring and have no independent registration timestamp.

## Whole substantia nigra

The [Ruijin Hospital PDCADxFoundation release](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html) provides individual, manually traced and reviewed quantitative susceptibility mapping (QSM) masks. The reference comprises the full extent of labels 11 and 12. The public validation partition has 100 cases. The organizers' hidden test partition was excluded.

A duplicate-input check before fitting identified identical files within development data and one shared neuromelanin image across partitions. A pre-fit amendment excluded all five implicated development records from both methods. The retained 195 training and 100 validation records had disjoint identifiers and input voxel hashes. All 100 validation cases were scored. The comparison used a fixed mask derived solely from the retained training labels.

| Measure | Individual model | Fixed mask |
| --- | ---: | ---: |
| Median bilateral Dice (95% interval) | 0.855 (0.850–0.862) | 0.655 (0.627–0.679) |
| Median left / right Dice | 0.852 / 0.862 | 0.650 / 0.677 |
| Median left / right center error, mm | 0.602 / 0.565 | 1.369 / 1.307 |
| Median left / right posterior containment | 86.0% / 87.4% | 76.6% / 73.3% |
| Both sides met all individual checks | 84/100 | 23/100 |

The primary measure averaged left and right Dice within each person, then took the median across people. The median of paired gains was **0.202** (95% interval 0.177–0.229). It can differ from the difference of the medians. The decision required all predictions, median Dice ≥0.70, its lower limit ≥0.65 and a positive lower limit on the paired gain. Both sides also needed median center error ≤2.5 mm and median posterior containment ≥75%.

The individual check required Dice ≥0.60, error ≤2.5 mm and containment ≥75% on each side. A descriptive breakdown after scoring showed all 16 misses involved containment, five bilaterally. All 100 cleared both other individual thresholds.

**Scope.** Containment measures the fraction of the predicted posterior subset inside the manual whole nigra on the same side. A dedicated posterior label would be needed to establish posterior boundary accuracy. This result does not validate diffusion registration, free-water estimation, disease discrimination or transfer to another scanner. The earlier [template and scanner tests](../README.md#diffusion-mri-and-free-water) retain their original results.

## Duration after motion censoring

The [Midnight Scan Club](https://openneuro.org/datasets/ds000224/versions/1.0.4) provided ten 30-minute resting-state sessions for each of ten participants. Its supplied temporal masks retained 72.5% of all frames. Median retained time was 24.0 minutes per session (interquartile range 18.5–27.8). Of 100 sessions, 65 had at least 20 retained minutes. Eight people had four qualifying sessions. The earliest four per person yielded the same 32 recordings for all durations.

| Retained duration | Frames | Median ICC(3,1) across four sessions (95% interval) | ICC after averaging pairs of sessions |
| --- | ---: | ---: | ---: |
| 6 min | 164 | 0.295 (0.132–0.328) | 0.364 |
| 12 min | 328 | 0.325 (0.200–0.408) | 0.417 |
| 20 min | 546 | 0.486 (0.337–0.540) | 0.534 |

The primary 20-minute minus six-minute difference in median ICC was **+0.191** (95% interval +0.101 to +0.304). The analysis required at least six people, median ICC ≥0.40 and a positive lower limit for the gain. The interval for the 20-minute ICC itself extends below 0.40. The secondary comparison of paired-session averages gave +0.170 (−0.032 to +0.370).

This comparison holds sessions and the supplied motion masks fixed. It estimates the effect of using more retained observations among people able to provide them. Retained time may span a longer acquisition. It does not establish a universal scan duration or a causal effect of censoring.

## Additional frame censoring

Two separate releases supplied matched parcel data and framewise displacement (FD). Each participant needed both runs in each of two visits. An additional FD ≤0.20 mm rule had to leave at least 100 frames and at least half the rows in every run. Comparators used all FD-observed frames or a random subset of the same size as the low-motion subset. Each row below uses the same people in all three conditions.

| Panel | Eligible | Runs below minimum | Observed ICC | Random ICC | Censored ICC | Censored minus observed (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Penn LEAD](https://openneuro.org/datasets/ds006779/versions/1.0.0), primary | 8/14 | 12/56 | 0.179 | 0.179 | 0.165 | −0.014 (−0.058 to +0.072) |
| [Multi-echo](https://openneuro.org/datasets/ds007637/versions/1.1.6), secondary | 6/7 | 1/28 | 0.102 | 0.094 | 0.087 | −0.015 (−0.073 to +0.079) |

Penn LEAD retained 18,510 of 25,075 frames and multi-echo retained 5,071 of 5,463 across planned runs. Neither achieved median ICC ≥0.40 or a positive lower limit for the gain. Penn LEAD also missed the 80% participant coverage requirement. Both differences versus random retention had intervals spanning zero. This analysis concerns an extra cutoff on processed derivatives. It cannot establish the value of upstream motion correction or justify removing motion quality control.

### Estimation and uncertainty

Each resting-state estimate used 200 cortical parcels, seven networks and all 28 within- and between-network summaries of Fisher-transformed correlations. For each condition the statistic is the median of the 28 two-way mixed, single-measure consistency coefficients. The FD analysis averaged two runs within each visit. Bootstrap intervals used 10,000 participant resamples, paired across conditions. At least 9,500 jointly estimable draws were required. All were estimable except one in the multi-echo panel. Secondary comparisons are descriptive. Intervals have no adjustment for multiplicity.

### Sources

- Wang F, Xiao B, Liu M, et al. [Foundation-Model-Driven Parkinson's Disease Auto Diagnosis Challenge (PDCADxFoundation)](https://doi.org/10.5281/zenodo.15094607). Zenodo, 2025.
- Wang F, Xiao B, Liu M, et al. *Harnessing Foundation Models for Parkinson's Disease Diagnosis from Multimodal MRI: The PDCADxFoundation Challenge and Comprehensive Dataset Analysis*. The [dataset authors](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html) list this manuscript as under review at Medical Image Analysis, MEDIA-D-26-04385, 2026.
- This data was obtained from the OpenNeuro database. Its accession number is ds000224. Gordon EM, Laumann TO, Gilmore AW, et al. [Precision Functional Mapping of Individual Human Brains](https://doi.org/10.1016/j.neuron.2017.07.011). Neuron 95, 791–807 (2017).
- We thank the investigators and participants of the linked Penn LEAD and multi-echo releases. The 4S256 cortical map and label table came from ds007637.
