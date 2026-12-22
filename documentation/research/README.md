# Imaging measurement studies

[White matter tracts and weak directional signals](tract_detection/README.md)

[Anatomical and scanner source separation](tissue_separation/README.md)

[Continuous diffusion maps, susceptibility and head rotation](signal_maps/README.md)

[Spatial origin of directional diffusion contrast](nigral_origin/README.md)

[Between-acquisition noise and directional tissue contrast](noise_variability/README.md)

[Human diffusion acquisition checks](human_acquisition/README.md)

[Head rotation, scanner coordinates and acquisition order in diffusion MRI](coordinate_transfer/README.md)

[Directional variation, signal loss and tissue evidence in diffusion MRI](directional_quality/README.md)

[Multitissue joint estimation of nigral free-water signal](multitissue/README.md)

[Joint estimation with anatomical outlines and repeat MRI](anatomical_repeats/README.md)

[Joint anatomical and diffusion signal estimation](joint_signal/README.md)

[Recovering a regional diffusion signal from mixed voxels](spatial_signal/README.md)

[QSM-guided nigral segmentation and sampling](qsm_segmentation/README.md)

[Anatomical ranking and nigral placement across reference datasets](nigral_placement/README.md)

[External nigral references and repeat 500/1,500 diffusion scans](freewater_independent/README.md)

[Brain mask exclusions and scanner repeatability in nigral diffusion MRI](freewater_mechanisms/README.md)

[Nigral placement, motion and susceptibility correction](freewater_alignment/README.md)

[Do recovered free-water measurements repeat?](freewater_sources/README.md)

[Free-water fitting with positive tissue tensors](freewater_tensor/README.md)

[Free-water repeat scans and manual nigral references](freewater_reference_design/README.md)

[Posterior nigral free water at 500 and 1,500 s/mm²](freewater_preprocessing/README.md)

[Free-water acquisition, signal modeling and repeatability](freewater_acquisition/README.md)

[Signal quality, tissue sampling and free-water fitting across scanners](freewater_scanners/README.md)

[Nigral segmentation in diffusion space and cross-scanner free water](nigral_transfer/README.md)

[Individual nigral segmentation and resting-state reliability](individual_references/README.md)

[Structural MRI reliability and motion](t1_reliability_followup/README.md) · [PIE validation overview](../validation.md)

## How to interpret the results

These studies evaluate specific measurement tasks. Exact reconstruction of a published matrix tests arithmetic. Repeated scans test stability. An anatomical comparison tests how well a region matches expert boundaries. Evidence for any one of these properties does not establish clinical utility. The research procedures below are opt-in. No clinical cutoff was adopted.

### Diffusion MRI and free water

PIE checks whether the retained gradient directions span the six tensor components and reports signal, tensor and bilateral coverage failures separately. The diffusion study functions support paired acquisitions, alternative shells, reversed phase encoding and structural guidance. Samples with unacceptable fits remain failures. A smaller error among fewer usable pairs can reflect selection.

| Comparison | Result | Interpretation |
| --- | --- | --- |
| [B-Q MINDED](https://doi.org/10.5281/zenodo.6473268), 38 people, two scanners | At b = 1,200 s/mm² one scanner had 38/38 usable repeat pairs with median absolute fractional anisotropy difference 0.0203 and relative mean diffusivity difference 3.34%. The other had 34/38. At b = 700 both had 25/38. | The favorable result depended on the acquisition. Shell selection also changed the number of directions. |
| [Valladolid](https://doi.org/10.18112/openneuro.ds008695.v1.0.1), 11 people | For the higher shell, median relative mean diffusivity difference was 5.84% on raw images and 3.42% on processed images. The median absolute fractional anisotropy difference rose from 0.0375 to 0.0397. | Processing also changed the anatomical reference. A single correction cannot be credited with the difference. |
| [BNU1, CoRR](https://fcon_1000.projects.nitrc.org/indi/CoRR/html/bnu_1.html), 57 people | 53 complete pairs, median relative mean diffusivity difference 6.67% (95% interval 5.24–9.20%). | Missed the 5% target and the requirement for complete pairs. |
| [ON-Harmony](https://openneuro.org/datasets/ds004712/versions/2.0.1), 11 people on two additional scanners | Posterior nigral free water was usable for 5/11 pairs as delivered, 4/11 after correction with direct placement and 3/11 after correction with T2 guidance. | No approach met the cross-scanner criterion. Invalid tissue fits were a major source of loss. |

A separate [PD25](https://nist.mni.mcgill.ca/multi-contrast-pd25-atlas/) template test found whole-nigra Dice of 0.730 left and 0.738 right. Only 53.4% and 61.1% of the predicted posterior voxels fell inside the respective manual masks. Both missed the 75% target. This motivated individual anatomical testing. Template results and diffusion-space accuracy remain separate questions.

### Connectivity arithmetic and repeatability

The [Penn LEAD](https://openneuro.org/datasets/ds006779/versions/1.0.0) and [multi-echo](https://openneuro.org/datasets/ds007637/versions/1.1.6) derivatives allow direct comparisons with published correlation matrices. PIE aligns both axes by parcel name and requires matching finite support. An arithmetic variant based on [Workbench's dot product](https://github.com/Washington-University/workbench/blob/v1.5.0/src/kloewe/dot/src/dot_avx512.h) uses promoted eight-frame groups and a single-precision remainder. It reproduced the 121 matrices of the held-out 4S556 parcellation exactly, including all 18,662,496 finite upper-triangle correlations. The three previously studied resolutions also matched. The held-out atlas uses the same scans. This result does not identify the original executable.

Across visits, median network ICC(3,1) after averaging two runs of 4S256 connectivity was 0.198 in Penn LEAD (14 people) and 0.169 in the multi-echo sample (seven). Neither reached 0.40. Both paired intervals for improvement over run one included zero.

### Image quality and motion

- On [UCLA LA5c](https://doi.org/10.18112/openneuro.ds000030.v1.0.0), the transferred T1 quality score had AUROC 0.803 against [reader exclusion grades](https://doi.org/10.1371/journal.pone.0184661). The cutoff flagged all 265 scans, including all 190 retained scans. These grades measure overall quality.
- The sequence-specific motion score detected 10/21 contrast-enhanced T1, 60/64 T2 and 46/76 FLAIR affected acquisitions in the [West China paired study](https://doi.org/10.6084/m9.figshare.30978316.v2). Only the secondary T2 panel met its operating targets. A paired-difference method subsequently detected 22/64 affected unenhanced T1 scans despite ranking all 64 pairs correctly.
- On [Copenhagen volunteer scans](https://doi.org/10.18112/openneuro.ds004332.v1.3.0), a locally calibrated T2 cutoff detected 8/12 instructed movements and cleared 11/12 still scans. It missed the required 10 detections. The secondary 3D T1 panel met its targets. Instructed movement has limited relevance to spontaneous patient motion.
- In [VS-SEG](https://doi.org/10.7937/TCIA.9YTJ-5Q73), 60 contrast-enhanced T1 scans served for calibration. A separate 90-scan challenge detected 19/90 large simulated perturbations while retaining 88/90 original scans. The original scans lack reference motion grades. These counts cannot estimate clinical sensitivity or specificity.

### Other controls

Common-region ventricular measurement did not reduce short-interval variation in Valladolid. Median within-person coefficient of variation was 1.278% with common regions and 1.259% with independent regions. On [USC neuromelanin imaging](https://openneuro.org/datasets/ds001242/versions/1.0.0), all 22 known translations were recovered within 0.5 mm RMS. Only 15 scan pairs passed the repeat selector. A translation control cannot establish biomarker validity. Synthetic checks for white matter lesion agreement also require separate validation against expert lesions.

### Data credits

We thank the study participants and providers, including Yong He and the BNU1 and CoRR teams, the [B-Q MINDED investigators](https://doi.org/10.3389/fnins.2025.1591169) and the [ON-Harmony investigators](https://www.nature.com/articles/s41597-025-04822-2). PD25 © 2016–2018 Yiming Xiao, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University, [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).

[Ma et al.](https://doi.org/10.1038/s41597-026-08395-6) provided the paired clinical images. Shapey, Kujawa, Dorent et al., [Segmentation of Vestibular Schwannoma from Magnetic Resonance Imaging, version 2](https://doi.org/10.7937/TCIA.9YTJ-5Q73), The Cancer Imaging Archive, obtained via the [NCI Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/collections/vestibular_schwannoma_seg/). Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Analyses derived image features, selected planes and simulated line mixtures. No images are redistributed.
