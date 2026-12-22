# Reproducing the nigral transfer study

[Results](README.md) · [Original segmentation study](../individual_references/README.md) · [Previous imaging comparisons](../README.md)

This is an opt-in research analysis. It retains the existing multimodal model, physical fit checks and clinical settings. It requires separate, access-controlled research directories outside PIE and the imaging environment. Keep images, identities, weights, transforms and participant-level estimates private.

## Data and dependencies

- Obtain the [Ruijin challenge](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html) development and validation archives under the provider's research terms. Use the fixed 195-record training subset in the [original study](../individual_references/reproduce.md). The transfer study checks the exact checkpoint and prediction digests from that experiment. A newly trained model may differ numerically. A changed model would require a new study record. No model weights are distributed.
- [ON-Harmony 2.0.1](https://openneuro.org/datasets/ds004712/versions/2.0.1) provides matched structural and diffusion acquisitions from two Nottingham scanners. The [data paper](https://doi.org/10.1038/s41597-025-04822-2) describes acquisition, defacing and the travelling-participant design.
- Use the existing imaging environment with Python 3.12, PyTorch, NumPy, NiBabel, SciPy, SimpleITK, ANTsPy and DIPY. The diffusion correction needs [FSL topup](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/topup/users_guide/index.html) and applytopup. Set `FSLDIR` to the installation. The training run used PyTorch 2.7.1 with CUDA mixed precision. Set the following shell variables to directories on the same analysis system.

| Variable | Contents |
| --- | --- |
| `REFERENCE` | Original challenge archives, frozen model and predictions |
| `PREVIOUS` | Prior Nottingham 11-person inventory, verified source files, corrected scans, templates and sealed scanner visits |
| `STUDY` | New private output directory |

The earlier comparator requires the original processing records. The input checker rejects an undocumented substitution. The public releases and source code alone do not include the exact checkpoints or private intermediate files required to replay these particular results.

## Execution

From the repository root, set the variables above and use the following steps. Each `--lock` accepts the independently recorded SHA-256 for the specified file. Preserve the input and output records before moving between stages. Scoring an existing output requires exact reproduction.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$STUDY"
python scripts/nigral_transfer_inputs.py "$STUDY" "$PREVIOUS" --jobs 3
python scripts/nigral_transfer_inputs.py "$STUDY" "$PREVIOUS" --verify --relist
python scripts/align_nigral_transfer.py "$STUDY" "$PREVIOUS" --jobs 2
python scripts/train_nigral_transfer.py "$STUDY" "$REFERENCE" fit --device cuda
```

The input stage checks the 40 T1 images and 162 additional files by content and size. Existing local T1 files in a verified OpenNeuro hierarchy may be supplied with `--anatomy`. The program also verifies the original 198-file inventory and the ordered correction records. The alignment stage constructs an independent control for each acquisition. It reuses the sealed T2-guided estimates from the first 11 people and computes that comparator for the remaining nine.

Record the digest of `student.pt` from `student.json` as `MODEL_HASH` before running prediction. Record the digest of `student-predictions.npz` as `PREDICTION_HASH` before opening validation masks.

```bash
python scripts/train_nigral_transfer.py "$STUDY" "$REFERENCE" predict --device cuda --lock "$MODEL_HASH"
python scripts/validate_nigral_sampling.py "$STUDY" "$REFERENCE" --lock "$PREDICTION_HASH"
python scripts/validate_nigral_transfer.py "$STUDY" "$PREVIOUS" measure --lock "$MODEL_HASH" --jobs 1
```

Freeze the complete per-acquisition file `transfer-visits.json` and the anatomical result file `reference-results.json` before pairing. Use the file digests for `VISIT_HASH` and `REFERENCE_HASH`.

```bash
python scripts/validate_nigral_transfer.py "$STUDY" "$PREVIOUS" score \
  --lock "$VISIT_HASH" --anatomy-lock "$REFERENCE_HASH" --jobs 2
python -m pytest -q tests/test_nigral_sampling.py tests/test_nigral_agreement.py \
  tests/test_individual_nigra.py tests/test_nigral_alignment.py
```

## Method specification

**Modality transfer.** A [teacher–student design](https://pubmed.ncbi.nlm.nih.gov/34633927/) uses the multimodal model only during training. PIE fits the one-channel U-Net from scratch with the original coordinate features, using 75% binary manual labels and 25% frozen teacher probabilities as soft targets. The loss combines equal-case soft Dice and binary cross entropy with positive weight two. The learning rate decreases from 0.002 to 0.0001 over 40 AdamW epochs, with weight decay 0.0001, batch size eight and seed 20261221. Training uses lateral flips, channel gain and offset jitter and Gaussian noise. The final epoch supplies the checkpoint. The reference volume averages training T1 images scaled by each image's 98th percentile and clipped to [0, 1.5]. No validation case contributes to that average.

**Independent placement.** [The transfer module](../../../pie/imaging/nigral_transfer.py) uses rigid registration with mutual information to bring the same-visit T1 to the training reference. Central T1 correlation must reach 0.40. The single-channel model predicts on that grid with the original 0.5 threshold and largest component per side. Independently align each corrected mean unweighted diffusion image to the same T1. Compose the baseline-to-T1 map with the inverse reference-to-T1 map in physical RAS millimeters. The paired visit and diffusion fit never guide placement.

**Regional sampling.** [The projection module](../../../pie/imaging/nigral_sampling.py) selects each side's posterior voxels below its median physical anterior coordinate. It samples at 64 subvoxel centers per destination voxel. At least 32 must lie inside the same posterior side. It requires distinct sides in anatomical order, adequate field of view and at least 95% of selected voxels inside the baseline brain mask. Source T1 and DWI units must be millimeters. Derived images with unspecified units must preserve the source dimensions and affine. The operation leaves the corrected DWI signal grid unchanged.

**Anatomical control.** The simulation uses a 2 mm grid centered on the study crop and rotated ten degrees about the superior axis. A separate 125-point lattice per included voxel measures containment within the full manual region. Discretization error measures same-side center displacement from the source posterior mask. The native and simulated containment measurements have different sampling supports. Their difference cannot be attributed solely to voxel size.

**Free water.** The same correction procedure checks the measured opposing phase directions, total readout times and gradients, runs topup with Jacobian modulation, aligns volumes rigidly and rotates the gradient vectors. There is no eddy-current correction. Both placement methods use the same multi-shell DIPY nonlinear fit with checks on input validity, solver status and tissue eigenvalues. Retain a scan only if at least three voxels and 80% of voxels have valid fits on each side. Average the two side means with equal weights. The [agreement analysis](../../../pie/imaging/nigral_agreement.py) retains the original denominator, compares methods on common complete pairs, and independently registers the two baseline images to estimate center stability.

**Statistics.** The primary endpoint is the median absolute within-person difference in percentage points. Positive bias means the second scanner gave higher values. Approximate limits of agreement are mean difference ±1.96 sample standard deviations. ICC(A,1) is a two-way single-measure absolute-agreement coefficient. All intervals use 10,000 participant bootstrap draws. The seed is 20261220 for the original anatomical summaries and 20261221 for scanner comparisons. Median intervals require at least two pairs. ICC requires at least three complete pairs, identifiable variance and at least 95% finite bootstrap draws for its interval. These estimates are conditional on the completed subset.

## Using the projection with an individual three-contrast mask

For an acquisition with all three aligned contrasts and a matched diffusion series, the projection itself can consume the original model's patch. The following example assumes a validated same-person structural reference and rigid mappings returned by PIE. The inputs must belong to the same person and acquisition protocol. Supply the corrected diffusion series, its rotated vectors and a brain mask on the baseline grid. The code does not verify participant identity.

```python
from pie.imaging.nigral_alignment import posterior_estimate, rigid_alignment
from pie.imaging.nigral_sampling import b0_to_source, project_posterior, verify_mm_grid

verify_mm_grid(raw_dwi, corrected_dwi, baseline, structural_t1, bvals, rotated_bvecs)
_, source_to_t1 = rigid_alignment(source_t1, structural_t1)
_, baseline_to_t1 = rigid_alignment(baseline, structural_t1)
mapping = b0_to_source(source_to_t1, baseline_to_t1)
labels, geometry = project_posterior(
    patch, source_t1.affine, baseline.shape, baseline.affine, mapping, brain=brain_mask
)
estimate = posterior_estimate(corrected_dwi, bvals, rotated_bvecs, labels)
```

Here `source_t1` is on the original challenge grid, and `patch` is the 80 × 48 × 16 prediction from `largest_sides` in array order. Use identity for the first map if the source and structural reference already share a physical frame. Inspect registration and coverage independently. A missing value indicates a failed measurement. This example illustrates the interface. The two releases used in this study cannot provide a real same-person test of the full three-contrast path.
