# From individual nigral masks to diffusion measurements

[Methods and reproduction](methods.md) · [Multimodal segmentation](../individual_references/README.md) · [Earlier free-water results](../README.md#diffusion-mri-and-free-water)

**The T1-only transfer did not meet the anatomical requirements.** It improved whole-nigra overlap over a fixed training mask. Its posterior region included too much tissue outside the manual whole-nigra boundary, especially after sampling on a diffusion-sized grid. The scanner comparison is therefore exploratory.

## What could be transferred

The [Ruijin challenge](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html) supplies matched quantitative susceptibility maps (QSM), neuromelanin-sensitive MRI and T1 images with reviewed individual labels. These archives lack matched diffusion acquisitions. The [ON-Harmony travelling-participant study](https://openneuro.org/datasets/ds004712/versions/2.0.1) supplies T1 and diffusion acquisitions, without the corresponding full set of inputs required by the multimodal model.

PIE uses the frozen three-contrast model as a teacher during training. A separate model learns from both its probabilities and the manual labels, and needs only T1 at inference. The same physical projection code accepts masks from either model. Only the T1-only model was evaluated on real diffusion scans. No participant or anatomy was matched between the two releases.

The analysis plans were recorded locally before the new measurements, with no external registration timestamp. Prior results in both sources were known. The study preserved the original training exclusions, 195 development cases and 100 separate manual validation cases. It did not use the challenge's hidden test set.

## Anatomical validation

| Measure, median across 100 people | Original three-contrast model | T1-only transfer |
| --- | ---: | ---: |
| Bilateral whole-nigra Dice | 0.855 | 0.792 |
| Native left / right center error, mm | 0.602 / 0.565 | 0.794 / 0.833 |
| Native left / right posterior containment | 86.0% / 87.4% | 78.1% / 74.6% |
| Simulated 2 mm left / right containment | 80.0% / 80.3% | 73.4% / 69.2% |
| Simulated 2 mm left / right center displacement, mm | 0.280 / 0.243 | 0.257 / 0.222 |
| People meeting all native checks bilaterally | 84/100 | 35/100 |

The T1-only Dice interval was 0.779–0.806. The fixed mask scored 0.655. Median within-person Dice change was +0.145 (95% interval +0.129 to +0.158) against the fixed mask and −0.062 (−0.069 to −0.052) against the teacher. The improvement over the fixed mask met the overlap criteria. The individual checks required Dice ≥0.60, center error ≤2.5 mm and containment ≥75% per side.

The group spatial rule required median containment ≥75% on each side. Native right containment was 74.62% (95% interval 72.71–76.71%). Both simulated sides missed the threshold. Both models met the simulated center displacement limit of 1 mm. These findings illustrate why matching the center alone cannot establish boundary accuracy. Containment uses whole-nigra references. It cannot establish the location of a true posterior subdivision.

## Cross-scanner free water

Twenty people contributed one scan on each of two Nottingham scanners. Eleven pairs had previously been analyzed using corrected diffusion and T2-guided atlas placement. Nine further pairs extended that comparison within the same release. Both methods used the same corrected signals, tensor validity checks and bilateral coverage rules. Each side needed at least three physically acceptable voxels and at least 80% of the selected voxels. All participants remain in the denominator.

| Panel | Individual complete pairs | Median absolute difference (95% interval), percentage points | T2-guided complete pairs | T2-guided median absolute difference, points |
| --- | ---: | ---: | ---: | ---: |
| All | 9/20 | 5.02 (2.03–8.25) | 6/20 | 4.25 |
| Original | 4/11 | 3.53 (1.76–8.25) | 3/11 | 3.07 |
| Extension | 5/9 | 6.19 (3.13–27.85) | 3/9 | 5.43 |

**Scanner agreement failed.** The study required 20/20 complete pairs, a median absolute difference ≤3 percentage points and an upper 95% limit ≤5 points. The new method missed all three criteria. Among the nine complete pairs, mean scanner 2 minus scanner 1 bias was +6.02 points with approximate limits of agreement from −11.72 to +23.76. The single-measure absolute-agreement ICC was −0.157 (95% interval −0.441 to +0.569). Small, selectively complete samples limit interpretation.

The new method yielded 27/40 usable scans compared with 16/40 for the T2-guided method. Only five people had valid pairs under both methods. On those five the median change in absolute error was +1.22 points (−1.91 to +6.15). There is no evidence here for improved scanner agreement. The unpaired medians refer to different subsets.

**Placement stability passed.** All 20 pairs provided locations. The median same-side posterior center separation after baseline alignment was 0.69 mm (0.47–0.95), below the 2.5 mm target. It was 0.79 mm in the original panel and 0.69 mm in the extension. Stable centers alone cannot establish anatomical accuracy or free-water agreement.

### Why measurements were missing

| Individual placement | Scanner 1 | Scanner 2 |
| --- | ---: | ---: |
| Regions placed | 20/20 | 20/20 |
| Bilaterally usable measurements | 18/20 | 9/20 |
| Acceptable voxel fits | 1,056/1,125 | 871/1,160 |
| Rejected for invalid tissue tensor | 69 | 280 |
| No nonlinear solution or failed optimizer | 0 | 9 |

All 13 unavailable measurements failed the bilateral coverage rule, four on one side and nine on both. Of 358 rejected voxel fits, 349 had tissue eigenvalues below tolerance. This concentration on scanner 2 identifies a failure to investigate. Acquisition, preprocessing, signal quality and partial volume remain possible contributors. The scanner data lack manual diffusion-space boundaries and a free-water reference.

**Implication.** Keep the method experimental. A direct same-person study needs multimodal anatomical inputs, diffusion MRI, manual posterior references and repeat scans on different scanners. For the fit failures, a prespecified analysis of attenuation by shell, noise and tensor validity on matched anatomy would help distinguish acquisition effects from placement effects. The reported thresholds and rejected fits remain unchanged.

## Data credits

- Wang F, Xiao B, Liu M, et al. [Foundation-Model-Driven Parkinson’s Disease Auto Diagnosis Challenge (PDCADxFoundation)](https://doi.org/10.5281/zenodo.15094607). Zenodo, 2025.
- Wang F, Xiao B, Liu M, et al. *Harnessing Foundation Models for Parkinson’s Disease Diagnosis from Multimodal MRI: The PDCADxFoundation Challenge and Comprehensive Dataset Analysis*. Listed by the [challenge organizers](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html) as under review at Medical Image Analysis, MEDIA-D-26-04385, 2026.
- We thank the participants and teams of [ON-Harmony](https://doi.org/10.1038/s41597-025-04822-2), [OpenNeuro ds004712](https://openneuro.org/datasets/ds004712/versions/2.0.1). The T2-guided comparison uses the [CIT168 atlas](https://doi.org/10.1038/sdata.2018.63). No images, subject-level measurements or weights are distributed.
