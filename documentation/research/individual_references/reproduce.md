# Reproducing the measurement studies

Run from the PIE repository root in the imaging environment with Python 3.12. Use a separate, access-controlled study directory outside the repository. Keep individual data, predictions and weights there. The study used NumPy 2.3.5, SciPy 1.15.3, NiBabel 5.4.2, pandas 3.0.3 and PyTorch 2.7.1. Results from new training runs can vary with numerical precision and library builds.

## Segmentation

Obtain the labeled training and validation archives from the [challenge provider](https://ruijin-imit.github.io/challenges/PDCADxFoundation-MICCAI2025/dataset.html) under its research-use terms. Set `STUDY` to a fresh study directory containing the original archives named `train.zip` and `val.zip`. The [driver](../../../scripts/validate_individual_nigra.py) checks both archive hashes and removes exact duplicate development inputs before fitting. Do not extract or edit the archives. The hidden test archive is unnecessary.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts"
: "${STUDY:?Set STUDY to the directory containing the archives}"
python scripts/validate_individual_nigra.py "$STUDY" train --device cuda
```

Record the digest in `fit.json` independently before prediction. Set `MODEL_SHA256` to that digest. After prediction record the digest in `predicted.json` independently before scoring and set `PREDICTIONS_SHA256` to that value.

```bash
python scripts/validate_individual_nigra.py "$STUDY" predict --device cuda --lock "$MODEL_SHA256"
```

```bash
python scripts/validate_individual_nigra.py "$STUDY" score --lock "$PREDICTIONS_SHA256"
```

The training command uses mixed precision with the CUDA option. Use `--device cpu` for full-precision training and prediction where appropriate. The driver refuses to overwrite the fitted model or predictions. Scoring reads the full masks only after checking the prediction digest. The primary and spatial results are in `segmentation.json`. The additional `descriptive-audit.json` reports participant counts missing each criterion. Categories may overlap.

### Model specification

[PIE's subject-specific module](../../../pie/imaging/individual_nigra.py) requires aligned QSM, neuromelanin-sensitive and T1 images. It checks the supplied 300 × 300 × 70 LAS grid with voxel sizes approximately 0.667 × 0.667 × 2 mm. A fixed training-derived crop uses half-open voxel ranges [110,190), [126,174), [15,31). Each channel is centered by its own median and divided by its interdecile range, then clipped to ±4. The network also receives position coordinates.

The binary 3D U-Net has 12, 24 and 48 channels, group normalization, SiLU activations, initial in-plane pooling, then 3D pooling, trilinear upsampling and skip connections. Training uses soft Dice loss plus voxel cross entropy with positive weight two, left-right flips and channel intensity jitter. AdamW uses a cosine schedule from 0.002 to 0.0001 with weight decay 0.0001, batch size eight and seed 20261220. Only the final weights after 40 epochs enter evaluation.

Both the network probability map and training prevalence mask use threshold 0.5 and the largest 26-connected component on each side of grid index 150. The low-index half is anatomical right. The [scoring module](../../../pie/imaging/nigra_evidence.py) gives sides equal weight and uses complete, uncropped manual labels. Posterior voxels have physical RAS y strictly below the within-side median. Empty predictions prevent success. Invalid references halt evaluation.

## Resting-state studies

Set `REST` to a new directory and `WB` to an executable Connectome Workbench path. The studies used Workbench 1.5.0 for CIFTI-1 to CIFTI-2 conversion. The [input utility](../../../scripts/retained_inputs.py) downloads the selected public derivatives and checks each release inventory against its expected digest. The combined inventory is 565 files. If a public release changes, verify its provenance before designing a new analysis.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts"
: "${REST:?Set REST to a private study directory}"
: "${WB:?Set WB to the wb_command executable}"
python scripts/retained_inputs.py "$REST"
python scripts/retained_inputs.py "$REST" --verify-only --relist
python scripts/validate_retained_connectivity.py "$REST" duration --wb "$WB" --jobs 2
python scripts/validate_retained_connectivity.py "$REST" fd
```

The [duration analysis](../../../pie/imaging/retained_connectivity.py) joins cortical vertices by hemisphere and vertex number, with matching mesh sizes. It excludes the medial wall and requires every cortical parcel to be represented. A supplied mask must contain 818 binary entries. A dense series is indexed by the mask. A compact series must contain exactly the retained rows in acquisition order. The first ceiling of duration divided by TR (2.2 s) retained frames defines each window.

The [motion comparison](../../../scripts/validate_retained_connectivity.py) matches motion and time series by acquisition and requires one FD value in mm per row. It selects the earliest two visits with both runs, before applying frame minima. Missing FD removes a frame in every condition. The random comparison draws without replacement from FD-observed frames, sorted by time, using seed 20261220 per dataset. Its frame count matches the censored run.

Both analyses compute off-diagonal Pearson correlations, clip at ±(1 − 10⁻⁷), apply Fisher's transform and average within each network pair. The bootstrap draws participants with replacement while retaining their complete repeated observations in each condition. Percentile limits use seed 20261220. See `duration.json` and `fd.json` for the aggregate measurements, differences and eligible counts. The scripts check exact agreement on repeated scoring.

### Synthetic checks

```bash
python -m pytest -q tests/test_individual_nigra.py tests/test_retained_connectivity.py
```

These tests exercise known label locations, missing predictions, full-field comparison, posterior direction, differentiability, vertex reordering, masking, random retention and consistency ICC calculations. They require no participant data.
