# Acquisition screening, repeat measurements and manual anatomy checks

[Results](README.md) · [Study index](../README.md)

## Registration and scope

PIE recorded the following specifications in local version history on 21 December 2026. This provides a sequence of decisions and measurements without an independent public timestamp. The prior San Diego, Valladolid and Ruijin analyses were already known.

| UTC | Decision before measurement |
| --- | --- |
| 13:49:10 | Set the primary eligibility conditions and repeatability rule before the catalog screen. Literature and example metadata had been reviewed. |
| 13:55:03 | Register a separate component study on ds006072 after inspecting the schedule, inventory and acquisition metadata, before processing diffusion intensities. |
| 13:58:15 | Specify a two-position comparison of full and interior sampling on previously used Ruijin cases. |
| 14:00:03 | Correct the input format after the first call stopped before scoring. Extract the nigral codes from the multi-structure reference map. |
| 14:01:58 | After observing the first 2 mm results, specify a fixed-volume exploratory comparison at two resolutions. Preserve the original result. |

The subsequent side-specific accounting of why visits failed was descriptive. No thresholds, fitted parameters or selected visits were changed in that audit. The original primary analysis requires verified data for joint susceptibility, eddy-current and motion correction, independent automated placement and linked, blinded bilateral posterior delineations. Whole-nigra labels qualify separately for containment. Neither tier had a matching diffusion cohort. No primary result was calculated.

## Eligibility and search limits

A human participant needs two separate visits or documented repositioned repeats. Each original acquisition must include at least two true b=0 volumes and at least 32 distinct axes at each nominal b-value of 500 and 1,500 s/mm² (inclusive ±50). The preferred reference schedule has at least six true zeros spanning half the volume timeline or more. PIE collapses near-parallel and antipodal directions within 0.5° by connected component before rotation, requires a full-rank tensor design on each shell and preserves actual diffusion weights for fitting. A direction audit does not establish opposing phase, repeated positioning or label provenance.

The first OpenNeuro pass selected 194 diffusion-tagged or title-matched studies and retrieved 611 tables. Expansion added multi-session MRI records and checked for inherited b-values in the dataset root when no participant table was found. Seven null entries accompanied seven catalog fetch errors. For each path type, the probe checked at most three 1,000-key pages, stopped on the first page containing tables and capped the inventory at 16 distinct object tags per study. Thirteen reached that limit. Five studies supplied tables only through the root check. All 621 sampled objects passed length and digest checks. Catalog version tags describe the snapshots at search time. Public bucket listings can change independently. Counts refer to files within studies, not independent subjects or unique protocols across studies.

The seven accessions with entries in both bands were ds001499, ds004024, ds004305, ds004498, ds005664, ds006072 and ds008162. Some entries are incidental values in other diffusion designs. None passed even the within-table minimum counts. Searches of publications and [DataCite](https://commons.datacite.org/) metadata also did not verify a complete series. No weights, directions, reference images or subjects were assembled from separate acquisitions to satisfy eligibility.

## Repeat study

- Use the [released baseline schedule](https://github.com/OpenNeuroDatasets/ds006072/tree/1.2.0) and an inventory locked by SHA-256. Select the first two numerically ordered distinct sessions explicitly marked baseline with the specified b1500 acquisition in each original participant. Omit replication identifiers and later baselines by design. Twenty filenames represented 14 distinct images. Require matching image and gradient identities within aliases and unique image identities across visits.
- Each scan has 103 frames at 2 mm isotropic spacing. The seven zeros are at indices 0, 1, 34, 48, 68, 88 and 102, counting from zero. Omit six b=250 frames. Fit 15 measurements at 500 and 60 at 1,500. Keep the 15 at 1,000 out of estimation. These are baseline visits in one study, without a cross-scanner contrast.
- All 42 field-map sidecars in the selected sessions lacked explicit diffusion linkage and had different phase-encoding matrix sizes from the diffusion acquisition. No diffusion sidecar supplied a field source. No opposing field was assigned by inference. Use SimpleITK rigid alignment to the mean b0 and rotate the directions once. This cannot correct susceptibility distortion or all eddy currents. The one-reference fit shares seven-reference preprocessing and placement.
- Register the masked MNI152NLin2009cAsym T2 template to the masked mean b0 using ANTs SyN independently per scan. Transfer posterior Pauli/CIT168 labels by nearest neighbor. Require ordered hemispheres and brain-mask Dice ≥0.80. ANTs reported unspecified units for intermediate images. PIE verified millimeters on the original images and retained the native spatial grid. Timing for calibration comes from volume indices.
- Use the existing fixed initialization and linear least-squares loss in the nonlinear two-compartment fit. Estimate amplitude, free-water signal fraction and a tissue tensor. The free fraction lies in [0, 1]. Reject solver failures, active amplitude or tensor bounds and negative tensor eigenvalues beyond numerical tolerance. A valid fraction ≤0.001 is recorded separately. Each side needs at least three valid fits and at least 80% of attempted voxels. Average the two side means equally.
- For the calibrated sensitivity, use the seven b0s in a twice-eroded brain mask to estimate common log-linear drift and a residual magnitude-noise scale. Preserve the original 103-frame timeline. Fit the Rician mean response. The estimate can include motion and physiology. It is an effective scale, without a reconstruction-specific noise measurement.
- Compute absolute differences in percentage points per person. Passing requires every planned pair, median ≤3 and upper 95% limit ≤5. Resample complete people 10,000 times with replacement, seed 20261221, and take percentile limits. Missing pairs remain failures for the decision. For prediction, compute each voxel's root mean square error over the omitted shell divided by its observed seven-frame mean b0. On the intersection of valid voxels, take a median per visit, average visits within a person, then summarize across people. Calculate changes within people before taking the median.

| Fit | Invalid tensor | Solver | Boundary | Valid near zero | Common voxel observations for prediction |
| --- | ---: | ---: | ---: | ---: | ---: |
| First b0 | 106 | 48 | 23 | 118 | Reference for the seven-frame comparison |
| All seven | 106 | 37 | 36 | 89 | 789 versus first |
| Calibrated | 100 | 15 | 47 | 107 | 796 versus all seven |

## Independent reference scoring

Reuse the [frozen predictions](../nigral_transfer/methods.md) for the 100 Ruijin validation cases. Use whole-nigra codes 12 (left) and 11 (right) from the reviewed QSM maps and treat other permitted codes as background. Confirm physical hemisphere order and reject reflected rigid transforms. The evaluation uses no hidden challenge test labels.

Define the posterior portion by the predicted side's median anterior-posterior coordinate. For each person, place one centered grid and another rotated 10° axially and shifted by half a voxel along each grid axis. Use 48 × 40 × 32 voxels at 2 mm and 64 × 54 × 44 at 1.5 mm. Measure predicted occupancy at 64 subvoxel centers per target voxel. Full selection requires at least 32 posterior hits. Interior selection requires 48 posterior and 56 whole-side hits.

For the exploratory fixed volume, rank full candidates by descending posterior hits, descending whole hits, increasing distance from the side's full sample centroid in millimeters and finally voxel index. Keep exactly 12 voxels at 2 mm and 29 at 1.5 mm per side, rounding 96 mm³ up to whole voxels. An undersized side fails. The selection function accepts neither manual outlines nor diffusion signals. Repeat selection and verify identical masks.

Score each side separately on a distinct lattice of 125 subvoxel centers per voxel. Count out-of-field samples as misses. Use each person's lowest containment across both positions and sides and the same person-level bootstrap as above. For the three-input model the median paired gains in worst containment with fixed volume were 11.70 points [11.08, 13.01] at 2 mm and 12.43 [11.80, 13.72] at 1.5 mm. Respectively 67 and 60 people newly met both criteria, with no losses. The reference anatomy retains its native through-plane resolution. These comparisons isolate sampling geometry and do not test image registration or biological repeatability.

## Reproduction

Use a research environment with PIE's imaging dependencies, PyTorch, requests, ANTsPy and SimpleITK. Use separate directories outside the source tree. Set `STUDY` to a new working directory, `REFS` to a template directory, `REFERENCE` to the authorized Ruijin archives and original frozen three-input predictions, and `TRANSFER` to the frozen T1 predictions. See the [earlier training and data instructions](../nigral_transfer/methods.md). Existing sealed files must match byte for byte. A changed public inventory requires a new review.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
mkdir -p "$STUDY" "$REFS"
python scripts/screen_water_inputs.py "$STUDY"
python scripts/screen_water_inputs.py "$STUDY" --extend
python scripts/screen_water_inputs.py "$STUDY" --summarize
python scripts/collect_water_baselines.py "$STUDY"
python scripts/prepare_water_baselines.py "$STUDY" --jobs 4
python scripts/measure_water_baselines.py "$STUDY" "$REFS" --jobs 4
python scripts/validate_nigral_reference.py "$STUDY" "$REFERENCE" "$TRANSFER"
python scripts/validate_nigral_reference.py "$STUDY" "$REFERENCE" "$TRANSFER" --fixed-volume
python -m pytest -q tests/test_water_protocol.py tests/test_nigral_reference.py
```

The repeat run checked the cached rigid volumes and rotation tables against their recorded hashes, then recomputed registration, fits, predictions and summaries. Both anatomy grids were rescored from the frozen predictions. Record-level and aggregate results matched byte for byte. The catalog summary was rebuilt from saved listings. This replay does not repeat data acquisition or model training.
