# Methods and reproducibility

## Prospective records

The following records were made locally on 21 December 2026. These Git identifiers belong to a separate study archive. They establish the local order of work and carry no independently certified timestamp. Prior experiments on Ruijin and AHEAD were known. The two atlas tests used newly acquired reference material. Each decision was fixed before its corresponding new analysis.

| UTC | Archive record | Plan | What was known |
| --- | --- | --- | --- |
| 22:53:33 | `c0f859a` | search.md | Earlier gradient screen and Valladolid protocol |
| 22:54:44 | `b354bf8` | plan.md | Existing T1 predictions and outcomes, before fitting the new ranker |
| 22:55:01 | `04761a4` | readers.md | CIT168 metadata and dictionary, before image access |
| 23:01:37 | `d3ace37` | musus.md | Earlier rank tests and MuSus metadata, before MuSus image access |
| 23:04:07 | `ef64f66` | limits.md | Four original comparisons, before limits or movement analysis |
| 23:15:00 | `6131868` | posterior.md | Shift results and unshifted QSM proxy, before comparing with T1 proxy results |

## Algorithm and checks

- [Anatomical ranking](../../../pie/imaging/nigral_rank.py) preserves the direct T1 model's largest component on each side. A separate confidence field averages direct inference and reflected inference after reversing the reflection. The two channels are each centered on the crop median, divided by the 90th minus 10th percentile and clipped to ±4. The susceptibility ranker uses 17 features. Three are spatial coordinates with lateral reflection symmetry. Each channel provides intensity and the local mean, residual and gradient magnitude at 1 and 2 mm.
- The same 195 development IDs as the T1 model provided 249,600 samples. Each contributed 256 foreground voxels, 512 neighboring background voxels within 3 mm and 512 uniform voxels. Uniform sampling may include foreground. The histogram gradient boosting model used 80 iterations, 15 leaves, learning rate 0.08, L2 penalty 1, no early stopping and seed 20261221. The scores rank voxels. The sampling scheme precludes interpreting scores as calibrated risks.
- The baseline [T1 core](../../../pie/imaging/nigral_placement.py) accounts for 1 mm positional uncertainty. Both challengers operate on exactly the original posterior candidate pool. The QSM rule combines the susceptibility rank and T1 confidence with weights 0.75 and 0.25. If QSM is absent only T1 is evaluated. Separate sides, smooth with 0.65 mm Gaussian standard deviation and integrate over 4 × 4 × 4 subpoints. Rank by descending mean score, then posterior occupancy and array order. Do not expand the pool to rescue insufficient volume.
- Each voxel grid had two positions, centered and rotated 10° around the superior axis with half-voxel offsets. The anatomy stays fixed. [Containment](../../../pie/imaging/nigral_rank_metrics.py) uses 125 equal-volume subpoints per selected voxel and nearest native reference values. Points outside the image count as zero. Missing or undersized sides fail adequacy. The worst value is the minimum across sides and positions within a person. Position sensitivity is the mean of the two absolute side-specific changes between grids.
- The primary comparison is QSM-assisted versus baseline at 2 mm on all 100 Ruijin cases. Improvement requires complete pairs, a strictly positive lower 95% limit for the median paired change, more passes gained than lost and median paired increase in position sensitivity ≤1 percentage point. Separate adequacy requires 90 passes. Resample people jointly, 10,000 percentile bootstrap replicates, resetting seed 20261221 for each endpoint. These intervals describe this benchmark under resampling. They do not address model selection, annotation bias or site variation. Other contrasts are secondary or exploratory.
- The [shared shift](../../../pie/imaging/nigral_recenter.py) searches integer model-grid steps up to 4 mm, respecting side and crop boundaries. Maximize the mean of the two within-side average QSM ranks minus 0.005 per squared millimeter. Resolve ties by shortest displacement, then lexicographic step. Require a penalized gain ≥0.01. Shift the T1 mask and confidence field together, leaving the QSM field and target grids fixed. Reproduce all original selections before movement. No label values enter this search. The reference-based ceiling instead picks the best possible subset independently for each position and side and returns only a scalar. It is unavailable to inference.
- The geometric proxy includes manual voxels strictly behind the median RAS anterior coordinate for each side, excluding any median plane. A shift benefit required the whole-structure improvement rule and nonnegative lower interval limit on this proxy. The final supplementary comparison used the same proxy on the original ranks without a pass threshold. Whole-structure gains and proxy gains are not independent.
- Verify frozen data and model hashes and reproduce the original masks and benchmark core scores. Save the automated choices before new reference scoring. AHEAD retains its prior strict failure. Its sensitivity analysis checks the two physical headers and direct index correspondence. The worst interpretation governs. Each new atlas requires rigid T1 similarity ≥0.40. Use that same transform for co-gridded QSM where available. No annotation-driven alignment.

## Reproduction order

Use a private data directory outside the repository. The study requires the original Ruijin archives, the [frozen T1 model and predictions](../nigral_transfer/README.md), [previous core scores](../freewater_alignment/README.md), [previous search and AHEAD data](../freewater_independent/README.md), and the original [screen table](../freewater_reference_design/README.md). These inputs have independent data-access conditions. The commands below use one CPU thread and an environment with the project and scripts directory on the Python path. Make the output directory first. The final group of commands requires eligible noncommercial research use of MuSus-100.

```bash
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 ANTS_RANDOM_SEED=20261219
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$out"
python scripts/verify_gradient_catalog.py "$out" "$screen/screen_table.json"
python scripts/prepare_nigral_rank.py "$out" "$ruijin" "$student"
python scripts/validate_nigral_rank.py "$out" "$ruijin" "$student" "$alignment"
python scripts/validate_cit168.py "$out" "$student"
python scripts/validate_ahead_rank.py "$out" "$prior" "$student"
python scripts/validate_musus.py "$out" "$student" --academic-research
python scripts/prepare_nigral_shift.py "$out" "$ruijin" "$student" "$prior" --academic-research
python scripts/validate_nigral_limits.py "$out" "$ruijin" "$prior" --academic-research
python scripts/validate_nigral_rank.py "$out" "$ruijin" "$student" "$alignment" --posterior
python -m pytest -q tests/test_nigral_rank.py
```

The catalog and four original validation commands accept `--replay` to score saved inputs or choices. The limits and posterior checks always read saved choices. Replaying saved decisions checks scoring reproducibility. It does not repeat image preparation, initial alignment or training. Input changes can invalidate fixed hashes. For new cohorts use a new study plan and separate output directory.

See [outcomes and interpretation](README.md) and [data definitions](sources.md).
