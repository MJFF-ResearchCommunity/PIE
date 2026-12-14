# Pre-registration: pooling T1 volumes across cohorts, on open data (IXI and two OpenNeuro datasets with PPMI)

**Status: FROZEN 2026-12-14**, before any volume of an IXI scan was read and before any harmonisation across
cohorts was computed on real values (hashes in the [run log](#run-log)). **Not run.** What has been seen is listed
under [Disclosure](#disclosure-what-has-already-been-seen).

## Why

PIE is meant to pool T1 volumes across the MRI CSF-SAA consortium (PPMI, ADNI, BEAT-PD, PPP, Stanford). So far:

- **Within PPMI** the spline-age ComBat of `harmonize.combat` passed its pre-registered test across PPMI's nine
  acquisition batches (13 December, [preregistration_harmonisation_ppmi.md](preregistration_harmonisation_ppmi.md)).
- **Outside PPMI** PIE's volumes hold up on two open datasets (13 December,
  [preregistration_bids_public.md](preregistration_bids_public.md)), but that test did not harmonise anything.
- **Pooling across cohorts is untested.** ADNI needs a data use agreement that is not in place.

This test uses open data as the stand-in. IXI is a public set of healthy adults scanned at three London sites on
three different systems, two of them 1.5 T; the two OpenNeuro Parkinson's datasets of 13 December add two more sites
with patients. Pooled with PPMI's nine batches that gives 14 batches in four cohorts.

It is a harder case than PPMI's own batches: other protocols, an earlier decade, other populations, cohorts with
controls only, and no shared acquisition standard. It asks the same three questions as the PPMI test, plus one:

1. **After harmonisation, can a classifier still tell which batch a control comes from?**
2. **Can it tell a PPMI control from an outside control?** (new)
3. **Are the controls' age effects kept?**
4. **Are PD − HC differences left as they are within batches?**

## Disclosure: what has already been seen

- **PPMI:** every result of 13 and 14 December on the same 215 controls and 908 patients (batch classifiers before
  and after ComBat, their chance levels, CovBat, age effects, PD − HC differences).
- **ds000245 and ds005892:** their volumes were computed on 13 December. Seen: agreement with others' FreeSurfer,
  age effects, PD − control differences in four structures per dataset, and their controls' z-scores under norms
  fitted on PPMI's controls **without harmonisation** (median |mean z| 0.33 and 0.18 over 15 structures; thalamus
  −0.6 and +0.7 SD). No harmonisation that includes them has been computed.
- **IXI:** in October, CAT12 measures of the nucleus basalis in the 274 participants aged 50 or more (age
  correlation, left/right ratio, by site; [preregistration_ch4_v2.md](preregistration_ch4_v2.md)). No FastSurfer
  output of an IXI scan existed before 14 December.
- **A pilot of three IXI scans** (14 December, before the freeze): the first participant the sample rule selects at
  each site, through PIE's two commands, to learn whether IXI's files are read at all. Looked at, as counts and
  flags only: 3 of 3 indexed, segmented, QC-passed and with an eTIV; no failure line; the scanner fields PIE
  read; that this script's loader returns three complete rows in three batches (247 s of compute). **No volume
  and no eTIV value was read or compared.** The three are processed again with everyone else in the run.
- **Counts in the Sample section** come from ages, sex, group labels and file names only.
- **Synthetic data:** the calibration and dry runs described under
  [Synthetic calibration](#synthetic-calibration-before-the-freeze). Every value and label in them is generated.

## Sample

| Cohort | Batches | Controls | PD | Source |
|---|---|---|---|---|
| PPMI | 9 (vendor × protocol phase × field strength) | 215 | 908 | The sample of the 13 December test, by its own loader, from the same table |
| IXI | 3: Guy's Hospital (Philips 1.5 T), Hammersmith Hospital (Philips 3 T), Institute of Psychiatry (GE 1.5 T) | 170, 87, 17 | 0 | `IXI-T1.tar` and the demographics sheet (brain-development.org, CC BY-SA 3.0) |
| ds000245 | 1 (Siemens Verio 3 T) | 15 | 30 | OpenNeuro, CC0; PIE's output of 13 December |
| ds005892 | 1 (Siemens TrioTim 3 T) | 22 | 33 | OpenNeuro, CC0; PIE's output of 13 December |
| **Planned** | **14** | **526** | **971** | |

Rules, fixed now:

- **PPMI: unchanged.** Each participant's earliest QC-passing, real-dated T1; healthy controls and PD; the nine
  batches with at least 10 controls. Its 31 controls under 50 stay.
- **Outside PPMI: participants aged 50 or more**, with a recorded sex, a group (control or PD) and a complete row
  from PIE: a segmentation passing `QC["t1"]`, a FreeSurfer eTIV and all 91 volumes.
  - **Why 50.** The gates were written for batches of similar age: the classifiers see volumes adjusted for age
    with a quadratic, and the age gate compares linear slopes. IXI runs from 20 to 86 years and PPMI's controls
    are 61.6 ± 11.7 (31 to 83). At 50 or more, IXI's three sites average 63.5, 62.8 and 67.5 years. The same bar
    was used for IXI in October. All 100 participants of the two OpenNeuro datasets are 52 or older.
  - **IXI's sheet** lists some participants twice; the first row counts, as in October. Of 581 participants with
    a T1, 563 have an age and a sex, and 274 of those are 50 or older.
- **Batches:** PPMI's label as on 13 December; `IXI|Guys`, `IXI|HH`, `IXI|IOP`; `ds000245`; `ds005892`.
- **At least 10 controls per batch**, as on 13 December. A smaller batch is excluded with its patients and counted.
- **Whatever PIE completes is the sample.** No scan is excluded by hand. If IXI loses scans to QC, the counts
  above shrink and are reported; nothing else changes.

## Processing of IXI (fixed)

IXI ships NIfTI files, not BIDS. `scripts/ixi_to_bids.py` checks the archive's sha256 (the one recorded on
15 October), copies the selected participants' images byte for byte into a BIDS folder, and writes a sidecar with
the site's vendor and field strength as IXI documents them, and `participants.tsv`. Then PIE's own two commands,
as on 13 December, at the freeze commit:

```bash
python scripts/ixi_to_bids.py --tar IXI-T1.tar --demographics IXI.csv --out <data>/ixi
python -m pie.imaging.run --zips <data>/ixi --work-dir <work>/ixi --workers 2 --threads 4
python -m pie.imaging.run --zips <data>/ixi --work-dir <work>/ixi --workers 4 --threads 2 --etiv
```

- **`IXI.csv`** is the first sheet of `IXI.xls` written out cell by cell, because the run environment has no reader
  for the old Excel format. Both files' sha256 are in the freeze entry.
- **Software:** FastSurfer at the pinned commit `d0d7d39` on the GPU, conformed to 1 mm as for every PIE scan;
  FreeSurfer 7.4.1 for the eTIV step; the aarch64 lock file's Python environment.
- **One pass.** A scan that fails is a failure and is counted. The only re-attempt allowed is after a machine
  event (standby, a killed unit), logged in the run log before the re-attempt.
- **ds000245 and ds005892 are not processed again:** their tables of 13 December are read (sha256 in the freeze
  entry).

## Method

Everything of 13 December is kept: the 91 FastSurfer volumes, `harmonize.combat(df, features, "batch", ["age",
"sex", "eTIV"])` with age as a cubic B-spline, the two fixed classifiers (multinomial logistic regression;
random forest, 500 trees), 10 repeats of stratified 5-fold cross-validation with seeds 20261015 + r.

**The frozen test, as it is.** `scripts/analyse_harmonisation_ppmi.py` is imported unchanged and its `analyse` is
called on the pooled sample. That gives gate 2 and the batch scores of gate 1. This script's own fold loop
must reproduce those batch scores before any permutation starts, or it stops.

**Gate 3, with the harmonisation's age term** (changed before the freeze, on synthetic data only). The frozen gate
compares two regressions per volume: within batch on the volumes as they are, and without batch terms on the
volumes harmonised with diagnosis protected. Both fit a straight line for age. That did no harm within PPMI, where
every batch holds patients and controls of similar ages. Here the control-only cohorts are aged 50 or more, so
the pooled controls and the pooled patients differ in age make-up; what a straight line misses of the age effect
then lands on the group term of the regression without batch terms, and the gap grows although nothing was
inflated ([synthetic check](#synthetic-calibration-before-the-freeze)). In this test both regressions use the
harmonisation's own age term (cubic B-spline, 4 df). The rows, sex and eTIV, the definition of d, the statistic
(largest absolute gap over the 91 volumes) and the bar (0.10) are the frozen gate's. The frozen gate's own number
is reported beside it and decides nothing.

**Gate 1c, the cohort.** In the same folds, after the same in-fold ComBat (by batch) and the same adjustment for
age, age², sex and eTIV, a second classifier of each kind is trained to tell PPMI's controls from the outside
controls. Its out-of-fold AUROC is averaged over the same 10 repeats.

- **These classifiers are trained and scored on controls aged 50 or more**, the age range every cohort has (495 of
  the 526 planned). Only PPMI has younger controls; telling one of those from an outside control is telling
  age. The younger controls stay in everything else: the ComBat fits, the age adjustment, gate 1, gate 2, gate 3.

**The chance level.** On 13 December the fold-wise procedure turned out to score below 0.50 when there is nothing to
find, so each score is read against its own reference
([preregistration_harmonisation_permutation.md](preregistration_harmonisation_permutation.md)), built the same way:

1. ComBat is fitted once on all analysed controls.
2. The batch labels are permuted.
3. Each batch's fitted shift and scale is put back according to the permuted label, and the cohort follows the
   label. The data then hold batch effects of realistic size, of exactly the form ComBat removes, and nothing else
   that follows the label.
4. The four scores are computed as on the real data.

One thing differs from 13 December, because the cohorts differ in who they hold (IXI's selected participants are
38 % male against 59 % of PPMI's controls, and only PPMI has controls under 50):

- **Reference (gates):** labels are permuted **within age band and sex** (under 50, 50 to 59, 60 to 69, 70 or
  more; 8 strata), 500 permutations, seeds 20261214 + i. Age and sex differences between batches therefore stay
  in the reference, and a classifier that reads a trace of age from the volumes is not counted as a batch signal.
- **Reported:** labels permuted freely, as on 13 December, 200 permutations with the same seeds.

**Norms across cohorts (reported, no gate).** In the folds of the first repeat, a normative model (age, age², sex,
eTIV; the 15 structures of the BIDS test) is fitted on the training fold's PPMI controls and scores every held-out
control, once on the volumes as they are and once after in-fold ComBat. Per batch and cohort: the median and
largest |mean z| over the 15 structures and the median SD of z. With n controls, a batch that fits the norms
perfectly still shows a median |mean z| of about 0.67 / √n.

## Gates

| Gate | Statistic | Threshold |
|---|---|---|
| 1. Batch removed (controls) | Macro one-vs-rest AUROC of predicting the batch from harmonised volumes, out of fold, mean of 10 repeats | **≤ 0.60, and ≤ 0.10 above the reference mean, for both classifiers** |
| 1c. Cohort removed (controls aged 50 or more) | AUROC of telling PPMI from outside, same folds and steps | **≤ 0.65, and ≤ 0.10 above the reference mean, for both classifiers** |
| 2. Age kept (controls) | Age β per decade of bilateral hippocampus, thalamus and lateral ventricles, harmonised, against the unharmonised within-batch estimate | **relative difference ≤ 0.10 for all three** |
| 3. Group differences kept | PD − HC Cohen's d per volume with diagnosis protected, against the unharmonised within-batch estimate; age as a spline in both | **\|difference\| ≤ 0.10 for all 91** |

- **Why both conditions for gates 1 and 1c.** The 0.10 allowance is the frozen test's bar of 0.60 counted from the
  measured chance level instead of an assumed 0.50.
  - The chance level can lie below 0.50 (0.375 and 0.441 on 13 December). A fixed bar alone is then too lenient.
  - It can also lie far above 0.50. On synthetic sets where the outside cohorts' volumes are skewed, the forest
    scores about 0.75 in the reference itself, because imperfectly removed batch effects are easy to read in
    heavy-tailed data. The allowance alone would then pass a forest that tells the batch at 0.85
    ([synthetic calibration](#synthetic-calibration-before-the-freeze)). A high chance level earns no room above
    the bar.
- **The two bars.** 0.60 for the batch scores is the frozen test's. The cohort scores get 0.65: on synthetic sets
  with nothing to find they average 0.53 (logistic) and 0.575 (forest), not 0.50, and reach 0.61; the in-fold
  fit leaves a small trace of its own in data with many small batches. At 0.60 one clean set in eight would fail.
- **The frozen test's own gate 3** (straight line for age) is reported and decides nothing here.
- **Gate 3** uses the patients of PPMI and of the two OpenNeuro datasets (971 planned) and the controls of all 14
  batches. IXI's batches hold controls only, the situation of a consortium cohort without patients.

## Outcomes (fixed now)

| Outcome | Rule | What PIE's documents will say |
|---|---|---|
| **Validated on open data** | All four gates hold | T1 volumes harmonised with spline-age ComBat pooled across four cohorts and 14 batches: batch and cohort scores inside the bar and the allowance, age effects and PD − HC differences kept. Limits as listed below |
| **Validated for location and scale only** | The only scores above the bar or the allowance are random-forest scores (batch, cohort or both); gates 2 and 3 hold | Pooled volumes may serve group comparisons with the outcome protected, normative z-scores and linear models. A nonlinear model can tell the cohort, so a classifier trained on pooled cohorts needs a cohort-aware evaluation (for example leave-one-cohort-out) |
| **Not validated** | A logistic score above the bar or the allowance, or gate 2 or gate 3 fails | ComBat is not used to pool PIE's volumes across cohorts until the failure is understood. The failing gate is named. PPMI's own result of 13 December stands |

A residual signal is called **detected** for a score with one-sided p ≤ 0.05 against the reference and an excess
above 0.03 (cohort forest: 0.05), more than any clean synthetic set gave. That is reported with every outcome and
changes none of them.

No threshold, sample rule, feature list or classifier changes after the freeze. A rerun is a new, dated
pre-registration: the script refuses to write a second result. ComBat stays PIE's default on every outcome.

## Reported regardless

- **The flow, as counts:** per dataset and batch, participants with a T1, complete rows, the age rule, controls and
  patients used; IXI's failures.
- **Every score** unharmonised and harmonised, with its lowest and highest repeat; the logistic scores from age,
  sex and eTIV alone.
- **Both references** for each of the four scores: mean, SD, 2.5th to 97.5th percentile, the excess, the one-sided p.
- **The frozen test's full output:** the three age βs per structure, the PD − HC d of every volume (within batch,
  protected, unprotected; straight line for age), the confounding report (counts, PD share and covariate means
  per batch, flagged batches).
- **Gate 3 per volume:** the two d values with the spline age term, the largest and the median gap.
- **Norms across cohorts**, per batch and cohort, before and after harmonisation.
- **Run times** and anything that went wrong.

## What this test does not show

- **ADNI, or a cohort whose label is entangled with cohort** (SAA is positive in about 88 % of PPMI's PD and about
  22 % of ADNI). Here diagnosis is the label, and IXI simply has no patients.
- **Scanner against population.** IXI's volunteers were scanned in London in the mid-2000s. ComBat removes any
  difference between a batch's controls and the pool, whether it comes from the scanner or from who was scanned,
  and this test cannot tell the two apart.
- **Machine against cohort.** PPMI's volumes were computed on the x86-64 laptop, the outside volumes on the ARM64
  machine. The platform check found differences of at most 0.2 %, far below a site effect, but machine and cohort
  are not separated here.
- **Patients outside PPMI** number 63, in two sites. Gate 3 is mostly a test of what control-only cohorts do to
  PPMI's own PD − HC differences. It compares effect sizes, not their uncertainty: p-values from pooled data
  harmonised with the outcome protected can still be too small (Nygaard 2016).
- **eTIV** is a covariate and is not harmonised. The reference keeps each batch's make-up by age band and sex, not
  by eTIV: where volumes do not follow eTIV on a straight line, a difference in eTIV between cohorts leaves a
  trace that counts as signal here.
- **Ages under 50** outside PPMI, other modalities, change over time, cortical thickness.

## Synthetic calibration (before the freeze)

Everything in this section is generated data of the planned shape: 14 batches in four cohorts, 526 controls and
971 patients, IXI without patients, outside participants aged 50 or more and PPMI's from 30. Every batch has a
shift and a scale in every volume, larger outside PPMI; patients differ from controls by 0.15 SD in every volume.

| Kind of set | What is in it | What the test should say |
|---|---|---|
| Clean | Nothing but what ComBat models | Validated |
| Skewed | Outside PPMI the noise of every volume is skewed: a difference of shape, which ComBat leaves | Location and scale only |
| Curved | A strongly curved age effect and nothing else | Validated: there is nothing of the scanner to find |

### What it changed in the design

1. **Gate 3's age term.** With the frozen gate's straight line for age the largest gap was 0.048 to 0.078 on eight
   clean sets and 0.102 to 0.116 on four curved sets: a fail where nothing is inflated. The group coefficient of
   the regression without batch terms moved, the residual SD did not. With the harmonisation's spline in both
   regressions the largest gap is 0.020 to 0.034 on all sixteen sets. The revised gate still sees a real
   distortion: ComBat fitted without protecting diagnosis gives 0.13 to 0.14 on four sets (the control-only
   cohorts pull the group difference from 0.15 to 0.085 SD).
2. **A bar beside the allowance.** In the skewed sets the forest tells the batch at 0.85 and the cohort at 1.00.
   Its reference scores 0.77 and 0.73, so the excess over chance is 0.085 for the batch, inside the allowance.
   The reference deals the skewed rows out to every label, and in heavy-tailed data the small errors of an in-fold
   fit are easy for a forest to read (within the truly skewed rows it told the shuffled cohort label at 0.87).
3. **Cohort classifiers on controls aged 50 or more.** Decided on principle, since only PPMI has younger controls.
   On the curved sets it made little difference: the cohort forest's excess was 0.015 on average with all
   controls and 0.023 with those aged 50 or more.
4. **The cohort bar at 0.65 and the cohort forest's detection floor at 0.05,** from the clean sets below.

### The final design on synthetic sets

Twelve permutations per reference and set; the chance level of a set is therefore known to about ±0.01.

| Kind (sets) | Score | Observed, mean (range) | Chance, mean | Excess, mean (range) | Excess, labels permuted freely |
|---|---|---|---|---|---|
| Clean (8) | Batch, logistic | 0.458 (0.454 to 0.463) | 0.456 | +0.003 (−0.002 to +0.007) | +0.002 |
| | Batch, forest | 0.490 (0.477 to 0.504) | 0.480 | +0.010 (−0.004 to +0.021) | +0.014 |
| | Cohort, logistic | 0.532 (0.506 to 0.560) | 0.523 | +0.009 (+0.001 to +0.025) | +0.002 |
| | Cohort, forest | 0.575 (0.547 to 0.612) | 0.559 | +0.015 (−0.018 to +0.045) | +0.035 |
| Curved (4) | Batch, logistic | 0.457 (0.452 to 0.461) | 0.455 | +0.002 (−0.000 to +0.004) | +0.001 |
| | Batch, forest | 0.490 (0.488 to 0.492) | 0.484 | +0.006 (+0.004 to +0.008) | +0.013 |
| | Cohort, logistic | 0.530 (0.512 to 0.557) | 0.519 | +0.011 (+0.002 to +0.020) | +0.001 |
| | Cohort, forest | 0.574 (0.549 to 0.602) | 0.552 | +0.023 (−0.001 to +0.050) | +0.035 |
| Skewed (2) | Batch, logistic | 0.454 (0.453 to 0.456) | 0.460 | −0.005 | −0.004 |
| | Batch, forest | 0.851 (0.850 to 0.852) | 0.766 | +0.085 (+0.083 to +0.087) | +0.087 |
| | Cohort, logistic | 0.522 (0.516 to 0.528) | 0.516 | +0.007 (+0.004 to +0.009) | −0.010 |
| | Cohort, forest | 0.999 (0.998 to 1.000) | 0.733 | +0.266 (+0.262 to +0.270) | +0.253 |

- **Gates 1 and 1c:** every clean and curved set is inside both bars and the allowance. Every skewed set fails
  both forests on the bar and passes both logistic scores.
- **The reference within age band and sex** tracks the cohort forest better than free permutation where age leaves
  a trace (curved sets: +0.023 against +0.035) and on clean sets (+0.015 against +0.035).
- **Gate 2:** the largest relative difference of an age effect over the sixteen sets of the first pass is 0.028
  (bar 0.10).
- **Detection floors:** the largest excess on a clean set is 0.007, 0.021, 0.025 and 0.045 for the four scores;
  the floors are 0.03, 0.03, 0.03 and 0.05.

### Full dry runs of the script

Seed 1, the whole script as frozen, 24 permutations per reference (so no p below 0.04). Scores are unharmonised →
harmonised, with the chance level and the excess in brackets.

| | Clean set | Skewed set |
|---|---|---|
| Batch, logistic | 1.000 → 0.467 (0.462; +0.005) | 1.000 → 0.463 (0.459; +0.004) |
| Batch, forest | 0.998 → 0.501 (0.482; +0.019) | 0.998 → 0.849 (0.755; +0.094) |
| Cohort, logistic | 0.989 → 0.549 (0.540; +0.009) | 0.987 → 0.558 (0.537; +0.021) |
| Cohort, forest | 0.997 → 0.513 (0.548; −0.035) | 1.000 → 0.999 (0.737; +0.262) |
| Age effects, largest relative difference | 0.016 | 0.013 |
| PD − HC, largest gap (with the frozen gate's straight line) | 0.024 (0.056) | 0.023 (0.051) |
| Outcome | Validated | Validated for location and scale only |

These numbers describe the generator, nothing else.

### What the calibration does not show

- The generator is simple: independent noise per volume, the same shift and scale structure everywhere. Real
  volumes are correlated and real batch effects are not drawn from one distribution.
- Eight clean sets cannot give a false-alarm rate. They show that the bars and floors are not inside the range
  of sets with nothing to find.
- A first pass (16 sets) ran with the cohort classifiers on all controls; its batch scores are identical to the
  ones above, as they must be.

## Where it runs

On the ARM64 machine (Surface, WSL2 Ubuntu 24.04 aarch64), as part of this pre-registration:

- FastSurfer segmentation there agrees with the laptop (platform check 1, 12 December).
- The eTIV step there reproduces the laptop's eTIV on folders the laptop segmented (platform check 2, 13 December).
  On folders segmented there it agreed with others' FreeSurfer 6 eTIV at r 0.999, −0.2 % (BIDS test, 13 December).

## Deviations policy

Any departure from this document is written in the run log before the step it concerns, with its reason. A scan
re-attempted after a machine event is named there first. A bug fix that changes no rule, threshold or statistic is a
logged deviation with new hashes and a new synthetic dry run. Anything else is a new pre-registration.

## Analysis code

- `scripts/ixi_to_bids.py`: IXI's archive as a BIDS folder. `tests/test_ixi_to_bids.py`: 4 tests on a fake archive.
- `scripts/analyse_pooling_open.py`: the pooled sample, the four scores, both references, the reading, the norms
  (`--synthetic` for the dry run, `--calibrate` for the synthetic sets). `tests/test_analyse_pooling_open.py`:
  11 tests on synthetic data, among them that the fold loop gives the frozen batch statistic exactly, that the
  cohort classifiers see only controls aged 50 or more, that the reference keeps each stratum's labels, each
  outcome of the reading, and gate 3's age term.
- Imported unchanged: `scripts/analyse_harmonisation_ppmi.py`, `scripts/analyse_harmonisation_permutation.py`,
  `scripts/analyse_bids_public.py` (its loader of PIE's work folders), `pie/imaging/harmonize.py`,
  `pie/imaging/normative.py`.

## Run log

Newest first.

### 2026-12-14: frozen

Frozen with the commit that adds this entry. No volume of an IXI scan has been read, and no harmonisation that
includes an outside dataset has been computed on real values. The draft, with the code, is commit `cabff66`.

**sha256 (LF line endings, as git stores them), taken in a clean clone at `cabff66`:**

| File | sha256 |
|---|---|
| `scripts/analyse_pooling_open.py` | `8f00611ad061c1314c998f6c19697cc16df79c6bd15fb8959a0868f1f1686f68` |
| `tests/test_analyse_pooling_open.py` | `1bc3c49b41d6404b39fe42ff3c0405ab0ea7b8758538199c7ae6f18c4ecfa591` |
| `scripts/ixi_to_bids.py` | `1650973fa7bdac681766d8e85ea1a72a7de9a76a5fa76a4531ccdf4af15af903` |
| `tests/test_ixi_to_bids.py` | `a94549ae4689bed277d891d61c3121055bfadca5cc80024333746c0cdff82d67` |
| `scripts/analyse_harmonisation_ppmi.py` (unchanged) | `e8ecc147a7c1fe52c76be6cbb32b10150224e5a91c814b00bbf1726db447b592` |
| `scripts/analyse_harmonisation_permutation.py` (unchanged) | `02eebaf3c7f25558bb431d4b496d0e8f57eab1ea532716c18af63540de8dcc0e` |
| `scripts/analyse_bids_public.py` (unchanged) | `d8a7dff1cd281cbaaab3a9c226b66d3fc7b6ab25c89bd6de2f20deffb74a1655` |
| `pie/imaging/harmonize.py` (unchanged) | `b67d0bb66da724fdf4b5fffe633b306a15a290c18e4cac8eb0bfeff8bf4f6245` |
| `pie/imaging/normative.py` (unchanged) | `fc4c22920b4203bf6acd0e172d302d71761d128bbc81cfd3a9e9564236e4bb18` |
| `pie/imaging/run.py` (unchanged) | `dbcd47482a576db506e5f2ad7f45e09159f6846bec0d2cd9426b7564423d132b` |
| `pie/imaging/index.py` (unchanged) | `a17cbed50304af986df8f67ccb57747e6362263f96c9aba41e9b8d01373ce18a` |
| `pie/imaging/convert.py` (unchanged) | `8887d21b12d7e7d7028b620658681bbd4366ebf013eb8854761354efd3b99438` |
| `pie/imaging/fastsurfer.py` (unchanged) | `598580d366d517cb0360f36a6420f7d2bf6f66b28f6273976c5288a0bdbbf723` |
| `pie/imaging/features.py` (unchanged) | `8ba9089f997ff72c35c308678b01185833305a1fb0145d5f8e34c9ffd31ed839` |
| `pie/imaging/manifest.py` (unchanged) | `2fbe5f0485253a983a4ff14d41b82b2f3ef35ab544b93deef7bf79962a09c3cf` |
| `pie/imaging/cohorts.py` (unchanged) | `ad9eec38ca17cec3be071a2e7e69984db3d0c58057dac3c5d09dd606c030d135` |
| `requirements-imaging-aarch64.lock` | `2c48f76d4c0f06aba871df482eac8c4a918ee20a3fe6187f24eb8ce66a7145dc` |

**Inputs:**

| Input | sha256 |
|---|---|
| `IXI-T1.tar` (4,840,816,640 bytes; read again today, equal to the 15 October record) | `56bbe911fbe967f7d1b830a552995263bdba281e0a6eb78e62f1c38d88a946a9` |
| `IXI.xls` (equal to the 15 October record) | `8880c4417d8c22f9489439f1b8977b1003ed7908be0294e44462aa71c2a3e78f` |
| `IXI.csv` (its first sheet, written out today) | `b18c055f4b62f4b7b8906a89883352f6e94157436b4a8500462fa1f76257855f` |
| PPMI: `fastsurfer_idps.csv`, the filled copy of 13 December | `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459` |
| ds000245: `fastsurfer_idps.csv` of 13 December | `f411d8e9180566483edd546ea96a9f5e422306552fd838c9ef27df97ccdf3eaa` |
| ds000245: `sessions.csv` | `821a28c8fd98e01efa559618050b4c6277117c7d9ac542731a9b294820a72301` |
| ds000245: `participants.tsv` | `7db0fc14c4c5882dcdd5cba307ff52d7ae30bff447b10c713ea40a4edd2d454e` |
| ds005892: `fastsurfer_idps.csv` of 13 December | `d9ebcce76f8903aa172a9c62b55fa24f8b16e9ea3d53a1e4748c7057eb613e08` |
| ds005892: `sessions.csv` | `31c8f4165815ea8d88a9992e65121bc79f39058a730af005ab2556e8f65eb14b` |
| ds005892: `participants.tsv` | `e82591daf4bfc74264e0b3bf261299563523bc2570e0abefda3454247c0fc8ff` |

PPMI's study tables are read from the drive as on 13 and 14 December.

**Environment:** the ARM64 machine; Python 3.12 from `requirements-imaging-aarch64.lock` (numpy 2.3.5, pandas 3.0.3,
scikit-learn 1.8.0, torch 2.7.1+cu128); FastSurfer from the laptop's checkout of `d0d7d39`; FreeSurfer 7.4.1 under
FEX-Emu.

**Checks before the freeze (no volume of an IXI scan, no pooled real value):**

- **Tests in the clean clone:** the 15 tests of the two new scripts and 35 of the unchanged harmonisation and
  BIDS-test files pass.
- **Dry runs:** the two [full dry runs](#full-dry-runs-of-the-script) ran the script with the sha256 above, byte for
  byte.
- **Calibration:** its second pass ran the version just before the bars and floors were set (sha256
  `b38490818e5a077d…`). The two versions differ only in the reading of the scores (the bars, the cohort forest's
  floor, comments), which the calibration does not use.
- **Sex is coded alike** (1 = male) by PPMI's loader, the loader of the outside datasets and `ixi_to_bids.py`.
- **Pilot:** as [disclosed](#disclosure-what-has-already-been-seen).

**Next:** the BIDS folder from the archive, PIE's two commands in one pass, then `analyse_pooling_open.py` once
with 16 worker processes.

## References

- IXI dataset: https://brain-development.org/ixi-dataset/ (CC BY-SA 3.0).
- Pomponio R, et al. Harmonization of large MRI datasets for the analysis of brain imaging patterns throughout the
  lifespan. *NeuroImage* 2020;208:116450.
- Nygaard V, Rødland EA, Hovig E. Methods that remove batch effects while retaining group differences may lead to
  exaggerated confidence in downstream analyses. *Biostatistics* 2016;17:29–39.
- Yoneyama N, et al. (ds000245) and Kemp AS, et al. (ds005892): see
  [preregistration_bids_public.md](preregistration_bids_public.md).
