# Pre-registration: PIE's T1 volumes outside PPMI, from two open BIDS datasets

**Status: FROZEN 2026-12-13**, before any image of the two datasets was processed for this test and before any
reference value was read (hashes in the [run log](#run-log)). **Run once on 2026-12-13: passed, all three gates.**
All 100 participants ended with a complete row. Against the FreeSurfer 6 volumes others produced for ds000245 the
median CCC is 0.875 (bar 0.75), the lowest r 0.774 (bar 0.65) and eTIV agrees at r 0.999, −0.2 %. The three age
effects have the expected direction with CIs excluding 0. Every number is in the [run log](#run-log).

## Why

Every T1 result in [validation.md](validation.md) comes from PPMI. PIE's BIDS input, its cohort-neutral participant
keys and its handling of a dataset it has never seen are tested on synthetic data only. The consortium's other
cohorts will arrive as BIDS folders, from scanners and sites PPMI does not have.

This test takes two open Parkinson's datasets that PIE has not been developed on and asks three things:

1. **Does PIE run from a BIDS folder with its own commands and no manual step?**
2. **Do its volumes agree with FreeSurfer volumes that someone else produced from the same images?**
3. **Do the age effects PIE shows in PPMI appear in these participants too?**

## Disclosure: what is already known

- **Metadata of both datasets**, read on 13 December to design the test: file listings, acquisition parameters, and the
  participant tables as aggregates (group counts, age range and mean, sex counts).
- **Of the reference, names and sizes only.** The public repository of the derivative holds a 126-byte pointer per
  file. No `aseg.stats` file was downloaded and no reference value was read.
- **One participant of ds005892** was segmented on this machine on 12 December as a display example for the viewer
  and served on 13 December as a smoke test of the eTIV step. No volume table was read from it and nothing was
  compared. It stays in the sample. **No image of ds000245 has been processed.**
- **PPMI's own results**, including the agreement and age figures quoted below, and a power analysis made for this
  test from PPMI's baseline volumes and the two datasets' ages ([Power](#power)).
- **Dry runs, none on these datasets' images:**
  - PIE's BIDS commands on a two-subject toy dataset built from FreeSurfer's public sample scan. It ran end to end
    (about 75 s a scan) and showed a gap, fixed before the freeze: PIE read a sidecar only when it sat beside the
    image, so scanner fields kept once at the top of a dataset (BIDS's inheritance principle, used by ds000245) were
    lost. `index.bids_metadata` now applies them.
  - The analysis script on fully synthetic values and labels (`analyse --synthetic`): all three gates pass on data
    built to pass; the tests cover each gate failing.

## Datasets

| | ds000245 | ds005892 |
|---|---|---|
| Source | OpenNeuro, CC0. Yoneyama et al., Nagoya University (PLoS One 2018) | OpenNeuro, CC0. Kemp et al., New York University; funded by MJFF |
| Participants | 45: 15 controls, 30 with Parkinson's disease | 55: 22 controls, 18 PD with normal cognition, 15 PD with mild cognitive impairment |
| Age, sex | 52–78, mean 66.2; 20 men, 25 women | 60–94, mean 68.9; 29 men, 26 women |
| T1w | One per participant, 0.51 GB. Siemens Verio 3 T; TR 2.5 s, TE 2.48 ms, TI 0.9 s, flip 8° | One per participant, 0.55 GB. Siemens TrioTim 3 T; TR 2.2 s, TE 2.26 ms, TI 1.1 s, flip 12° |
| Layout | BIDS 1.0.2; scanner fields in one root-level `T1w.json`; no session level | BIDS 1.8.0; a sidecar beside each image; no session level |
| Faces | Removed by the submitters (`mri_deface`; four images by `pydeface`) | Removed |
| Reference | FreeSurfer `aseg.stats` for all 45, from OpenNeuro's fMRIPrep 21.0.2 derivative (`OpenNeuroDerivatives/ds000245-fmriprep`, `sourcedata/freesurfer`) | None |

- **Groups.** ds005892 names them in `participants.tsv`. ds000245 has no group column and no data dictionary: the
  group is read from the participant label (`CTL` control; `ODN` and `ODP` Parkinson's disease, the paper's two
  patient groups, split by olfaction). The split within PD is not used.
- **The reference's FreeSurfer version** is the one bundled with fMRIPrep 21.0.2 (6.0.1). The version lines of the
  files are recorded at the run; a different version is reported, not a reason to stop.
- **Why these two.** Both are open, hold Parkinson's patients and controls with a T1w, age and sex, and were not
  used to build PIE. ds000245 has FreeSurfer output made by others. ds005892 adds a second site and older
  participants. A third candidate, ds001907, was dropped: the public bucket lists a T1w for 9 of its 46 participants.

**Download** (`analyse_bids_public.py fetch`): the T1w images with their sidecars, the participant tables and
dataset descriptions, and the 45 reference `aseg.stats` files (about 10 kB each), from OpenNeuro's public buckets.
Each file is checked against the size and MD5 its source states, and listed with its sha256 in
`fetch_manifest.csv`. No functional image is downloaded.

## Processing (fixed)

For each dataset, from the BIDS folder, with PIE at the freeze commit:

```bash
python -m pie.imaging.run --zips <data>/<dataset> --work-dir <work>/<dataset> --workers 2 --threads 4
python -m pie.imaging.run --zips <data>/<dataset> --work-dir <work>/<dataset> --workers 4 --threads 2 --etiv
```

- **Software:** FastSurfer at the pinned commit `d0d7d39` on the GPU; FreeSurfer 7.4.1 for the eTIV step; the
  aarch64 lock file's Python environment.
- **One pass.** A scan that fails is a failure and is counted. The only re-attempt allowed is after a machine event
  (standby, a killed unit), logged in the run log before the re-attempt; the analysis is then also reported with
  those scans counted as failures.
- **No manual step:** no file is renamed, edited or excluded by hand, and no option is added for either dataset.

## Gates (all three for "validated on two open datasets")

| # | Layer | Statistic | Threshold | Source of the threshold |
|---|---|---|---|---|
| 1 | End to end (technical) | In each dataset, the share of participants with a T1w that end with a complete row: a segmentation passing PIE's `QC["t1"]` and a FreeSurfer eTIV | **≥ 95 % in both** (at least 43 of 45 and 53 of 55) | Fixed at the freeze. In PPMI 898 of 899 new scans processed (October) and all 183 scans of the December eTIV fill got an eTIV; defaced images from other sites may do worse, so the bar leaves room for two losses per dataset |
| 2a | Agreement with others' FreeSurfer (technical), ds000245 | Median over 15 structures of Lin's CCC, PIE against the reference; 2,000-resample participant bootstrap CI | **≥ 0.75** | Fixed at the freeze. Against PPMI's FreeSurfer 7.3.2 the median was 0.87 (0.80 in the weakest vendor group; 1,080 scans). Here the FreeSurfer is another major version and there are 45 scans, so the bar sits below PPMI's weakest group; it is the bar of the thickness test |
| 2b | Same | Lowest Pearson r among the 15 structures | **≥ 0.65** | Fixed at the freeze. PPMI's lowest was 0.81. With 45 scans a true 0.81 gives a sample value under 0.65 about once in 100 |
| 2c | Same | eTIV: Pearson r, and the mean difference as a share of the reference mean | **r ≥ 0.95 and under 5 %** | The eTIV gate PIE passed on PPMI (r 0.992, +0.3 %, 40 scans), unchanged |
| 3 | Age (biological), both datasets | Partial Pearson correlation with age of hippocampus, thalamus and lateral ventricles (left + right), given sex, eTIV, Parkinson's disease (yes/no) and dataset | **All three in the expected direction (hippocampus and thalamus negative, ventricles positive) with a 95 % CI (Fisher z) excluding 0** | The three structures named in the harmonisation test. In PPMI: −0.475, −0.506 and +0.441 (985 baseline controls and patients aged 52 or more; sex, eTIV, diagnosis and batch removed) |

**The 15 structures of gate 2:** left and right putamen, caudate, pallidum, thalamus, hippocampus, amygdala and lateral
ventricle, and the brainstem. PPMI's comparison also used 15 subcortical structures; if its list differed in one
structure, the two medians are not exactly like for like. FreeSurfer 6 calls the thalamus `Thalamus-Proper`; the
two names are matched.

**Samples:**
- **Gate 1:** every participant with a T1w image in the downloaded folder.
- **Gate 2:** ds000245 participants whose segmentation passes `QC["t1"]` and who have a reference file. Robust-z
  outliers stay in (PIE flags them for review, it does not fail them); the result without them is reported.
- **Gate 3:** complete rows of both datasets with age, sex and a group.

### Power

- **Gate 3.** PPMI's age slopes, in residual SDs per year, were applied to the two datasets' real ages (within-dataset
  SD 7.1 years; expected partial r −0.47, −0.50, +0.43) with PPMI's residual correlations between the three
  structures. Probability that all three pass, from 20,000 simulations:

  | Effects, as a share of PPMI's | All 100 scans | 90 scans |
  |---|---|---|
  | 100 % | 1.00 | 0.99 |
  | 75 % | 0.91 | 0.86 |
  | 60 % | 0.68 | not simulated |

- **Gate 2b.** About 0.99 for the weakest structure if it matches PPMI's weakest (0.81).
- **Gate 2a.** Not computed: the CCC depends on the level difference between FastSurfer and FreeSurfer 6, which is
  not known. The bootstrap CI is reported.
- **Gate 2c.** PPMI's r was 0.992; a sample of 45 at that level cannot fall to 0.95 by chance.

## Reported regardless, no gate

- **The flow, as counts:** participants, T1w images, indexed, segmented, QC passes, eTIVs, complete rows, failure
  lines, robust-z outliers; whether the hashed participant keys are the ones `cohorts.subject_key` gives.
- **Per structure** (the 15, and 12 more: accumbens, ventral diencephalon, cerebellar cortex and white matter,
  inferior lateral ventricle on each side, third and fourth ventricle): n, r, CCC, ICC(2,1), bias of PIE − reference
  in mm³ and per cent, 95 % limits of agreement.
- **Gate 2 summaries** with bootstrap CIs (median CCC, median r, lowest r), and without robust-z outliers.
- **Age:** the three correlations by dataset and in controls only, beside PPMI's.
- **PD − control** difference in each dataset, in residual-SD units given age, sex and eTIV: putamen, hippocampus,
  thalamus, lateral ventricles. No expectation is set: in PPMI the putamen difference is about −0.1.
- **Against PPMI's controls:** each dataset's controls scored by a normative model fitted on PPMI's controls (age,
  age², sex, eTIV), without any harmonisation: mean and SD of z per structure, and how many of the 15 means lie
  beyond half an SD. Beside it, the spread of PPMI's own nine acquisition batches under the same model. This says
  how far a new site sits from PPMI before harmonisation.
- **The reference's FreeSurfer version lines** and the scanner fields PIE read.

## What this test does not show

- **Pooling with PPMI.** Harmonisation is not tested here, and one small site cannot test it: ComBat sets a
  site's location and scale from that site's own controls, so after it those controls match the pool by
  construction, and held-out checks inherit the bias measured on 13 December. That needs several sites, or ADNI.
- **Other modalities' BIDS paths** (diffusion, FLAIR, neuromelanin), and the container.
- **Cortical thickness.**
- **Field strengths and vendors beyond these two:** both datasets are Siemens 3 T. The independent reference covers
  one site, 45 scans, and FreeSurfer 6.

## Consequences (fixed now)

| Outcome | Status and action |
|---|---|
| All three gates pass | T1 volumes: "validated on two open datasets outside PPMI" added to the T1 row; BIDS T1 input moves from "synthetic tests only" to validated. Pooling across cohorts stays untested |
| Gate 1 fails | The BIDS path is not validated. Each failure is diagnosed after the result is recorded; a fix is a code change, and a re-test is a new dated pre-registration |
| Gate 2 fails | External agreement is not shown. The PPMI result stands as it is, with the limit "not reproduced against FreeSurfer 6 on an outside dataset" |
| Gate 3 fails | Recorded the same way, by structure |

No threshold, structure list or sample rule changes after the run. PIE's defaults do not change on any outcome.

## Deviations policy

Any departure from this document is written in the run log before the step it concerns, with its reason. A scan
re-attempted after a machine event is named there first. A second run of the analysis is a new, dated
pre-registration: the script refuses to write a second result.

## Where it runs

On the ARM64 machine (Surface, WSL2 Ubuntu 24.04 aarch64), because the laptop is kept for CPU-only work. That is part
of this pre-registration, not a deviation from it:

- FastSurfer segmentation there agrees with the laptop (platform check 1, 12 December: lowest Dice 0.99983, largest
  volume difference 0.20 %).
- The eTIV step there, FreeSurfer 7.4.1 under emulation, reproduces the laptop's eTIV on folders the laptop
  segmented (platform check 2, 13 December). Here it runs on folders segmented on this machine, a combination the
  checks did not cover. Gate 2c compares the outcome with an outside reference, so an error there would show.

A pass therefore holds for this machine's path. It is not a comparison of the two machines.

## Analysis code

- `scripts/analyse_bids_public.py`: `fetch` (download and checks) and `analyse` (the gates; `--synthetic` for the dry run).
- `tests/test_analyse_bids_public.py`: 14 tests on synthetic data: each gate passing and failing, the loader's
  counts, FreeSurfer 6 names, the download checks, the run-once guard.
- PIE code changed before the freeze, on the toy dataset only: `pie/imaging/index.py` (`bids_metadata`),
  `pie/imaging/convert.py`, `pie/imaging/batch.py`; test in `tests/test_cohorts.py`.

## Run log

Newest first.

### 2026-12-13: run once. Passed, all three gates

| Gate | Result | Threshold | |
|---|---|---|---|
| 1. End to end | ds000245 45 of 45 complete; ds005892 55 of 55 | ≥ 95 % in both | **pass** |
| 2a. Median CCC, 15 structures | 0.875 [0.815, 0.900] | ≥ 0.75 | **pass** |
| 2b. Lowest r | 0.774 (right pallidum) [0.590, 0.881] | ≥ 0.65 | **pass** |
| 2c. eTIV | r 0.999; mean difference −0.18 % | r ≥ 0.95, under 5 % | **pass** |
| 3. Age, pooled (n 100) | hippocampus −0.397 [−0.554, −0.214]; thalamus −0.586 [−0.704, −0.437]; lateral ventricles +0.470 [+0.297, +0.613] | expected direction, CI excluding 0, all three | **pass** |

No deviation from this document. No threshold, structure list or sample rule changed.

**Before the run**

- **Clean clone at the freeze commit** `c5b95fb`; every hash of the freeze entry re-checked there.
- **Download** (94 s): 210 files, 1,060 MB. All 210 matched the size and MD5 their source states.
  - ds000245: 50 files, 505.9 MB, 45 T1w images.
  - ds005892: 115 files, 553.6 MB, 55 T1w images.
  - Reference: 45 `aseg.stats` files, 0.44 MB; derivative repository at commit `80174d7`.
  - `fetch_manifest.csv` sha256 `0c144803237055c790b15132b7adb1968cf93bc377644a16a3b9fd56a51b3f8c`.

**The run** (22:04 to 23:15 UTC, one pass, both commands returned 0 for both datasets)

- **Time:** 4,092 s of compute for 100 scans, 41 s a scan with two workers on a GPU shared with another job.
  ds000245 1,866 s (segmentation and statistics 26 min, eTIV 6 min); ds005892 2,226 s (31 min, 7 min).
- **Nothing re-attempted.** No failure line, no error in the log, and Windows logged no sleep or resume during the run.

**Flow**

| | ds000245 | ds005892 |
|---|---|---|
| Participants in `participants.tsv` | 45 | 55 |
| With a T1w; T1w images | 45; 45 | 55; 55 |
| Indexed; segmented | 45; 45 | 55; 55 |
| Failure lines | 0 | 0 |
| Pass `QC["t1"]`; with eTIV; complete | 45; 45; 45 | 55; 55; 55 |
| Robust-z outliers (review flag) | 0 | 1 |
| Participant keys as `cohorts.subject_key` gives them | yes | yes |
| Groups | 15 control, 30 PD | 22 control, 33 PD |
| Without age or sex | 0 | 0 |
| Scanner fields PIE read | Siemens Verio, 3.0 T (all 45; from the root-level sidecar) | Siemens TrioTim, 3.0 T (all 55) |
| Acquisition dates | none in the dataset | none in the dataset |
| eTIV, mean (range) | 1.437 L (1.181 to 1.794) | 1.527 L (1.189 to 1.959) |

**Gate 2: agreement with the reference, ds000245** (45 participants; all pass QC and all have a reference file)

- **Reference version.** All 45 files carry `mri_segstats.c,v 1.121 2016/05/31`, the FreeSurfer 6.0 source. The
  files do not state the release number.
- **Summaries:** median CCC 0.875 [0.815, 0.900]; median r 0.952 [0.934, 0.968]; lowest r 0.774 [0.590, 0.881].
  Without robust-z outliers: the same (ds000245 has none).
- **The CI of the lowest r reaches below the bar** (0.590 against 0.65). The gate was set on the estimate.
- **Three of the 15 structures have a CCC under 0.75** (left amygdala 0.665, right pallidum 0.702, right amygdala
  0.725). The gate was set on the median. In the amygdala the correlation is high (0.89, 0.92) and the level
  differs: PIE's volumes are 10 to 12 % larger.
- **Level.** PIE is larger in 12 of the 15 structures, by 0.6 to 11.5 %; smaller in brainstem (−5.3 %), right
  pallidum (−4.1 %) and right lateral ventricle (−0.3 %).
- **eTIV:** r 0.999, CCC 0.999, ICC 0.999; PIE − reference −2.66 mL (−0.18 %); limits of agreement −17.6 to
  +12.3 mL; means 1,436.5 and 1,439.2 mL. Both come from FreeSurfer's registration-based estimate (7.4.1 here, 6.0
  there).

Volumes in mm³; bias is PIE − reference; n 45 in every row.

| Structure | r | CCC | ICC(2,1) | Bias | Bias % | 95 % limits of agreement | PIE mean | Reference mean |
|---|---|---|---|---|---|---|---|---|
| Left putamen | 0.969 | 0.951 | 0.952 | +85 | +1.9 | −147 to +316 | 4,457 | 4,373 |
| Right putamen | 0.964 | 0.904 | 0.906 | +175 | +3.9 | −89 to +438 | 4,638 | 4,464 |
| Left caudate | 0.970 | 0.916 | 0.918 | +126 | +4.0 | −58 to +309 | 3,282 | 3,157 |
| Right caudate | 0.943 | 0.860 | 0.863 | +170 | +5.3 | −98 to +439 | 3,387 | 3,216 |
| Left pallidum | 0.840 | 0.775 | 0.779 | +92 | +4.7 | −206 to +389 | 2,051 | 1,960 |
| Right pallidum | 0.774 | 0.702 | 0.707 | −85 | −4.1 | −461 to +292 | 1,981 | 2,065 |
| Left thalamus | 0.911 | 0.901 | 0.903 | +110 | +1.7 | −511 to +732 | 6,555 | 6,445 |
| Right thalamus | 0.942 | 0.889 | 0.891 | +260 | +4.1 | −251 to +771 | 6,536 | 6,276 |
| Left hippocampus | 0.956 | 0.769 | 0.773 | +254 | +6.8 | +41 to +467 | 3,969 | 3,716 |
| Right hippocampus | 0.952 | 0.839 | 0.842 | +191 | +4.8 | −37 to +420 | 4,152 | 3,960 |
| Left amygdala | 0.891 | 0.665 | 0.670 | +167 | +11.5 | −22 to +356 | 1,611 | 1,444 |
| Right amygdala | 0.917 | 0.725 | 0.729 | +157 | +9.7 | −18 to +333 | 1,776 | 1,619 |
| Left lateral ventricle | 1.000 | 1.000 | 1.000 | +95 | +0.6 | −218 to +409 | 17,089 | 16,993 |
| Right lateral ventricle | 0.999 | 0.999 | 0.999 | −37 | −0.3 | −461 to +387 | 14,232 | 14,269 |
| Brainstem | 0.980 | 0.875 | 0.878 | −1,094 | −5.3 | −2,494 to +306 | 19,620 | 20,714 |

The 12 structures reported without a gate:

| Structure | r | CCC | ICC(2,1) | Bias | Bias % | 95 % limits of agreement | PIE mean | Reference mean |
|---|---|---|---|---|---|---|---|---|
| Left accumbens | 0.802 | 0.675 | 0.680 | +57 | +15.0 | −61 to +175 | 439 | 382 |
| Right accumbens | 0.931 | 0.671 | 0.676 | +76 | +18.1 | 0 to +151 | 494 | 419 |
| Left ventral diencephalon | 0.837 | 0.678 | 0.682 | +260 | +7.5 | −170 to +690 | 3,736 | 3,476 |
| Right ventral diencephalon | 0.883 | 0.700 | 0.704 | +273 | +8.0 | −94 to +640 | 3,675 | 3,402 |
| Left cerebellar cortex | 0.974 | 0.970 | 0.971 | −382 | −0.8 | −2,338 to +1,574 | 47,498 | 47,880 |
| Right cerebellar cortex | 0.976 | 0.964 | 0.965 | −746 | −1.5 | −2,764 to +1,271 | 48,717 | 49,464 |
| Left cerebellar white matter | 0.799 | 0.793 | 0.796 | −211 | −1.5 | −2,381 to +1,958 | 13,976 | 14,187 |
| Right cerebellar white matter | 0.895 | 0.877 | 0.880 | −179 | −1.3 | −1,607 to +1,250 | 13,259 | 13,438 |
| Left inferior lateral ventricle | 0.985 | 0.950 | 0.951 | +98 | +15.3 | −108 to +303 | 737 | 639 |
| Right inferior lateral ventricle | 0.988 | 0.956 | 0.957 | +85 | +14.0 | −29 to +198 | 691 | 606 |
| Third ventricle | 0.992 | 0.984 | 0.985 | +62 | +3.6 | −69 to +193 | 1,798 | 1,735 |
| Fourth ventricle | 0.964 | 0.963 | 0.964 | −16 | −0.9 | −248 to +216 | 1,789 | 1,805 |

**Gate 3: age** (partial correlation; pooled model: sex, eTIV, PD, dataset; within a dataset: sex, eTIV, PD;
controls: sex, eTIV, dataset)

| Sample | n | Hippocampus | Thalamus | Lateral ventricles |
|---|---|---|---|---|
| **Pooled (the gate)** | 100 | −0.397 [−0.554, −0.214], p 6e-5 | −0.586 [−0.704, −0.437], p 4e-10 | +0.470 [+0.297, +0.613], p 1e-6 |
| ds000245 | 45 | −0.336 [−0.581, −0.036], p 0.029 | −0.612 [−0.772, −0.378] | +0.519 [+0.255, +0.711] |
| ds005892 | 55 | −0.480 [−0.666, −0.239] | −0.615 [−0.760, −0.411] | +0.432 [+0.180, +0.630] |
| Controls only | 37 | −0.282 [−0.566, +0.062], p 0.11 | −0.365 [−0.626, −0.031], p 0.034 | +0.390 [+0.060, +0.644], p 0.022 |
| PPMI, for reference | 985 | −0.475 | −0.506 | +0.441 |

- Each dataset alone shows all three effects with a CI excluding 0.
- **In the 37 controls alone the hippocampus CI includes 0.** The pooled result rests on patients and controls together.

**Reported, no gate**

- **PD − control**, in residual-SD units given age, sex and eTIV. No expectation was set, and none of the eight
  is a test:

  | | Controls, PD | Putamen | Hippocampus | Thalamus | Lateral ventricles |
  |---|---|---|---|---|---|
  | ds000245 | 15, 30 | +0.13 | −0.02 | +0.73 | +0.08 |
  | ds005892 | 22, 33 | −0.22 | −0.28 | −0.28 | +0.32 |

  The thalamus value in ds000245 is the largest. With 15 controls its standard error is about 0.3, and that
  dataset's controls also sit low on thalamus against PPMI's norms (below). It is not explained here.

- **Against PPMI's controls**, no harmonisation. Normative model (age, age², sex, eTIV) fitted on the PPMI
  controls the harmonisation test's loader returns.
  - **PPMI's own batches under that model:** median |batch mean z| 0.310 over the batch-by-structure means; largest 2.80.
  - **ds000245 controls (15):** median |mean z| 0.333; largest 0.694; 4 of the 15 means beyond half an SD (left
    thalamus −0.63, right thalamus −0.56, left lateral ventricle +0.55, brainstem −0.69).
  - **ds005892 controls (22):** median |mean z| 0.183; largest 0.686; 2 of 15 beyond half an SD (left thalamus
    +0.69, right thalamus +0.67).
  - **Read:** a new site's controls sit about as far from PPMI's norms as PPMI's batches sit from each other. The
    two sites differ from each other by 1.2 to 1.3 SD in thalamus, in opposite directions from PPMI (each offset
    is 3 to 4 standard errors of its mean): a site effect of the size harmonisation is for. The brainstem offset
    of ds000245 is 2.8 standard errors; every other offset is under 2.6. None of these is a test.

  | Structure | ds000245 mean z | SD | ds005892 mean z | SD |
  |---|---|---|---|---|
  | Left putamen | +0.03 | 0.57 | −0.17 | 1.01 |
  | Right putamen | +0.22 | 0.49 | −0.16 | 0.90 |
  | Left caudate | +0.23 | 0.96 | +0.30 | 1.13 |
  | Right caudate | +0.25 | 0.94 | +0.04 | 1.12 |
  | Left pallidum | +0.44 | 0.87 | −0.38 | 0.75 |
  | Right pallidum | +0.39 | 0.66 | −0.08 | 0.84 |
  | Left thalamus | −0.63 | 0.71 | +0.69 | 0.77 |
  | Right thalamus | −0.56 | 0.76 | +0.67 | 0.97 |
  | Left hippocampus | +0.11 | 0.71 | −0.18 | 0.83 |
  | Right hippocampus | +0.33 | 0.92 | −0.22 | 0.77 |
  | Left amygdala | 0.00 | 0.69 | −0.30 | 1.01 |
  | Right amygdala | −0.01 | 0.66 | −0.01 | 0.86 |
  | Left lateral ventricle | +0.55 | 0.84 | −0.07 | 1.10 |
  | Right lateral ventricle | +0.41 | 0.91 | −0.11 | 0.95 |
  | Brainstem | −0.69 | 0.97 | +0.38 | 1.30 |

**Where the text above and the frozen script differ**

- **The PPMI sample of the normative comparison.** The text says "PPMI's own nine acquisition batches". The frozen
  script scores every control the loader returns: **221 controls in 10 batches**, not the 215 in 9 that the
  harmonisation test kept. Counted after the result (counts only): the batches hold 86, 27, 24, 17, 14, 13, 12,
  11, 11 and 6 controls, and the harmonisation test leaves out the batch of 6. The script was not changed and the
  numbers above are those of the 10 batches. The largest batch mean (2.80) is taken over all 10; which batch gives
  it was not computed. PPMI's batch means are in-sample: the model was fitted on those same controls.
- **Age range of the norms.** PPMI's controls are 31 to 83 years old; ds005892 has participants up to 94, so some
  of its z-scores extrapolate.

**Limits** (beyond [What this test does not show](#what-this-test-does-not-show))

- **One reference site.** Agreement is shown on 45 people from one Siemens 3 T scanner, against FreeSurfer 6. The
  lowest r has a CI reaching 0.59.
- **Defaced images.** Both datasets were defaced by their submitters, and the reference was computed from the same
  defaced images. PPMI's are not defaced. An effect of defacing common to both methods would not show here.
- **eTIV on this machine.** The eTIV step ran on folders segmented on the ARM64 machine, a combination the platform
  checks did not cover. Gate 2c is the first outside comparison of it: r 0.999, −0.18 %.
- **No dates.** Neither dataset states acquisition dates, so the dated-session path was not exercised.

**Status** (as fixed under [Consequences](#consequences-fixed-now)): T1 volumes validated on two open datasets
outside PPMI; BIDS T1 input validated. Pooling across cohorts stays untested. PIE's defaults do not change.

Result file `bids_public_result.json`, sha256 `e3973e3a88057444ecdab7d3b7126bf895c21fab7423a6a81b09af8e517f6fbc`
(kept with the run; not in the repository).

### 2026-12-13: frozen

Frozen with the commit that adds this entry. Nothing of either dataset has been downloaded except the metadata
named under [Disclosure](#disclosure-what-is-already-known); no image of ds000245 has been processed; no reference
value has been read.

**sha256 (LF line endings, as git stores them):**

| File | sha256 |
|---|---|
| `scripts/analyse_bids_public.py` | `d8a7dff1cd281cbaaab3a9c226b66d3fc7b6ab25c89bd6de2f20deffb74a1655` |
| `tests/test_analyse_bids_public.py` | `c3f5fe30750a982cb01ec5ceafa0b07b8146f0d1fdcf3cac41bb51042dff8b24` |
| `pie/imaging/run.py` | `dbcd47482a576db506e5f2ad7f45e09159f6846bec0d2cd9426b7564423d132b` |
| `pie/imaging/index.py` | `a17cbed50304af986df8f67ccb57747e6362263f96c9aba41e9b8d01373ce18a` |
| `pie/imaging/convert.py` | `8887d21b12d7e7d7028b620658681bbd4366ebf013eb8854761354efd3b99438` |
| `pie/imaging/fastsurfer.py` (unchanged; the thickness test's frozen hash) | `598580d366d517cb0360f36a6420f7d2bf6f66b28f6273976c5288a0bdbbf723` |
| `pie/imaging/features.py` | `8ba9089f997ff72c35c308678b01185833305a1fb0145d5f8e34c9ffd31ed839` |
| `pie/imaging/manifest.py` | `2fbe5f0485253a983a4ff14d41b82b2f3ef35ab544b93deef7bf79962a09c3cf` |
| `pie/imaging/cohorts.py` | `ad9eec38ca17cec3be071a2e7e69984db3d0c58057dac3c5d09dd606c030d135` |
| `pie/imaging/normative.py` | `fc4c22920b4203bf6acd0e172d302d71761d128bbc81cfd3a9e9564236e4bb18` |
| `pie/stats/agreement.py` | `8a700fc869972835cf4ac2bf6fd2a9b218f92b7f249bafaa6990f74a2ec3cc94` |
| `scripts/analyse_harmonisation_ppmi.py` (unchanged; its loader gives the PPMI sample of the normative comparison) | `e8ecc147a7c1fe52c76be6cbb32b10150224e5a91c814b00bbf1726db447b592` |

**Environment:** the ARM64 machine; Python 3.12 from `requirements-imaging-aarch64.lock` (torch 2.7.1+cu128, pandas
3.0.3, numpy 2.3.5, scipy 1.15.3, nibabel 5.4.2); FastSurfer from the laptop's checkout of `d0d7d39` (file-identical
to the pin, checked 12 December); FreeSurfer 7.4.1 under FEX-Emu 2612.

**Checks before the freeze (no image of the two datasets, no reference value):**

- **Tests:** the 14 tests of this script and the 5 of `tests/test_cohorts.py` pass; 45 related tests of the BIDS,
  diffusion, fMRI and manifest code pass.
- **Toy dataset** (FreeSurfer's public sample scan as two BIDS subjects): both of PIE's commands ran; two complete
  rows in 126 s; the scanner fields of the root-level sidecar are read after the fix; a second run gave identical
  volumes and eTIV; the loader of this script read the result (2 of 2 complete, keys as expected).
- **Synthetic dry run** (`analyse --synthetic`; every value and label fake): gate 1 44 of 45 and 54 of 55; gate 2
  median CCC 0.968 [0.956, 0.973], lowest r 0.964, eTIV r 0.988 at −0.9 %; gate 3 −0.672, −0.537, +0.583. These
  describe the generator, nothing else.
- **PPMI's table for the normative comparison** is the filled copy of 13 December (sha256
  `17851f6d852090cdaea2b0710fe80dda93a19a839747e4260baf919a92228459`), read by the harmonisation test's own loader.

**Next:** download, both datasets through PIE in one pass, `analyse` once.
