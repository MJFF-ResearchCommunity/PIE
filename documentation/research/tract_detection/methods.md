# Methods and reproduction

[Overview](README.md) · [Tables](results.md) · [Spatial protocol](plan.md) · [Detection protocol](weak.md) · [Acquisition protocol](design.md) · [Intervention protocol](ablation.md)

## Which tissue enters the measurement?

PIE maps separate cerebral peduncle and medial lemniscus fields into physical space using the [JHU ICBM-DTI-81 atlas](https://bmap.ucla.edu/portfolio/atlases/ICBM_DTI-81_Atlas/) distributed with [FSL](https://git.fmrib.ox.ac.uk/fsl/data_atlases/-/blob/FinalFive/JHU-labels.xml). Atlas versions can differ in [left-right orientation and labeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC3555077/). The preparation step checks exact label dictionaries, file digests and hemisphere signs in physical coordinates. A rigid mapping from [PD25](https://nist.mni.mcgill.ca/multi-contrast-pd25-atlas/) to JHU moved the two posterior origins 2.95 and 2.85 mm. This is a geometry check. There is no participant-specific tractography here.

The [previous smooth estimator](../tissue_separation/methods.md) cancels fitted contributions from the anterior region, exterior trends, red nucleus and subthalamic nucleus. For the new estimator, the two smoothed tract fields are sampled at native voxel centers relative to the predicted posterior origin and multiplied by estimated exterior occupancy. Given this matrix P, the covariance gains a term 100 PPᵀ. This penalizes sensitivity to coherent tract signals while keeping the original constraints. The optional argument `tracts` in `pie.imaging.anatomical_separation.separation_weights` enables this change. Zero profiles leave the weights unchanged.

The [Ruijin data](https://doi.org/10.5281/zenodo.15094607) provide manual anatomy for rendering simulated signals, with frozen T1 and susceptibility-based estimates for placement. The prior training atlas used 195 eligible training cases. A further 100 previously studied cases supplied the same disjoint 40-case calibration and 60-case scoring partitions for all experiments. The simulation uses new random draws. PIE renders the exterior source from a displaced JHU probabilistic corticospinal tract (CST) field sampled on the manual subvoxel grid. Neither the CST probabilities nor manual target boundaries enter the weighting model. Both tract definitions share atlas space. A successful transfer across definitions does not establish suppression of individual white matter in vivo.

## Detection and acquisition

The fit estimates a symmetric trace-free matrix in each of two frames. At each pose, the anatomical matrix rotates with the head while the scanner matrix remains fixed. Each matrix has five coefficients. The [design search](design.md) uses only the geometry of the ten-column joint system. The worst theoretical standard error factor assumes independent, equally informative directions. No participant performed the simulated movements.

The primary score is the square root of the nonnegative part of the bilateral mean inner product of the two alternating-direction fits, separately per component. A shared spatial error can persist across halves. Each component must strictly exceed its own calibration cutoff. Each cutoff is the 39th of 40 ordered person-level maxima over the two settings in which that component is absent. Every design and intervention has a separate calibration. The fixed 0.03 amplitude comparator uses an inclusive threshold. The [challenge implementation](../../../pie/imaging/tract_challenge.py) pairs the underlying response, noise and placements across mixtures. Signal amplitudes are directional coefficients, not free-water fractions.

## Measured comparisons

The [repeat visits](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) and [ON-Harmony Nottingham scanner pairs](https://openneuro.org/datasets/ds004712/versions/2.0.1) use the [frozen human protocol](../tissue_separation/human.md) and T1 placement. Both sides and all offsets must be usable. Cross-acquisition dot products depend on response magnitude as well as directional agreement. Each offset moves the estimated target and its surrounding fields together. The original smooth measurements were required to match the prior records exactly. Two acquisitions cannot identify the full ten-coefficient model. No simulation threshold is applied to people.

The [matched 7 T specimen](https://doi.org/10.6084/m9.figshare.28211843.v1) from [Zhu and colleagues](https://doi.org/10.1038/s41597-025-04932-x) is a separate transfer check. PIE transfers the susceptibility label into diffusion space, estimates the fraction of each voxel covered at 64 subvoxel centers and solves a two-column linear model for tract and exterior. The eroded native diffusion label supplies an overlapping interior reference. Both masks can share segmentation lineage. This one-specimen control concerns the cerebral peduncle only.

We thank the contributors and participants of the source studies. PD25 © 2016–2018 Yiming Xiao, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University, [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The specimen data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Obtain all inputs from their providers under the applicable terms. No images, derived atlas arrays or participant records are distributed here.

## Reproduction

Run from a checkout with LF endings and PIE imaging dependencies. Use an empty private OUT. PRIOR is the completed [anatomical separation study](../tissue_separation/methods.md) including the neighbor atlas and human records. RUIJIN, FROZEN and VISITS have the same meanings as there. ATLAS is the FSL data/atlases directory. PD contains the two 1 mm files named in [the preparation driver](../../../scripts/prepare_tract_study.py). EXO is the verified specimen directory from [the transfer study](../signal_maps/methods.md). Keep images, templates and individual records private.

```bash
set -e
umask 077
export PYTHONPATH="$PWD:$PWD/scripts"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
mkdir -p "$OUT"
cp documentation/research/tract_detection/{plan,weak,design,ablation}.md "$OUT/"
python -m pytest -q tests/test_tract_detection.py
python scripts/prepare_tract_study.py "$OUT" "$ATLAS" "$PD"
python scripts/validate_tract_study.py "$OUT" "$PRIOR" "$RUIJIN" "$FROZEN" calibrate
python scripts/validate_tract_study.py "$OUT" "$PRIOR" "$RUIJIN" "$FROZEN" test
python scripts/validate_measured_tracts.py "$OUT" "$PRIOR" "$VISITS" "$EXO"
python scripts/validate_tract_controls.py "$OUT" "$PRIOR" "$RUIJIN" "$FROZEN" calibrate
python scripts/validate_tract_controls.py "$OUT" "$PRIOR" "$RUIJIN" "$FROZEN" test
```

The scripts check the frozen protocols, input and output hashes before dependent calculations. Differences in registration, floating-point libraries or input versions may prevent exact replay. Investigate any mismatch before interpreting results. The aggregate outputs are `schedule.json`, `geometry.json`, `calibration.json`, `challenge.json`, `paired.json`, `specimen.json`, `control_calibration.json` and `control.json`.
