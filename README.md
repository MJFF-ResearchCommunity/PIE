# <img src="assets/icon.png" width="46" align="absmiddle" alt=""> Parkinson's Insight Engine (PIE)

PIE is a Python library for Parkinson's research. Analyze **clinical assessments, medication
histories, genetics, biospecimens, digital measures and brain scans** from
[PPMI](https://www.ppmi-info.org/) or your own cohort.

Start with a single table to track changes in movement, sleep or cognition. Combine measurements
across visits to test a hypothesis or compare predictive models. If your study includes scans,
**Brain Explorer** lets you inspect the anatomy behind those measurements in 3D.

[Clinical data](#work-with-clinical-data) · [PPMI tables](#load-ppmi-tables) · [Machine learning](#compare-classifiers) · [Brain Explorer](#try-brain-explorer) · [Imaging](#analyze-scans) · [Validation](#check-the-evidence) · [Docs](documentation/README.md)

![Brain Explorer views from left to right — a 3D T1 MRI, the same brain with the caudate and putamen highlighted, an axial dopamine transporter PET scan and a diffusion MRI fractional anisotropy map](assets/screenshots/open-scans.jpg)

**Brain Explorer** · The first two views show the same T1 MRI. Fading the outer anatomy reveals FastSurfer's
estimates of the caudate (blue) and putamen (pink). The PET and diffusion images on the right
come from two other volunteers.
[Image sources](#image-sources)

## What can I study with PIE?

| Research question | Data and analysis |
| --- | --- |
| How do movement and daily activities change over time? | Calculate [MDS-UPDRS totals](documentation/stats.md#mds-updrs-totals), summarize [Hoehn and Yahr stages](documentation/stats.md#hoehn--yahr) and [model repeated visits](documentation/stats.md#longitudinal). |
| Do sleep, mood or smell scores vary with cognition? | Compare non-motor assessments with [correlations](documentation/stats.md#correlate) or adjust for age and other variables with [regression](documentation/stats.md#regress). |
| How does medication use change alongside symptoms? | [Clean medication histories](documentation/data_preprocessor.md), calculate [levodopa equivalent daily dose](documentation/stats.md#ledd) and align doses with visits. |
| Do biomarker levels differ by genetic status? | [Define carrier groups](documentation/experiment.md#cohort) for LRRK2, GBA or SNCA, [compare](documentation/stats.md#compare) blood or CSF measurements and [correct for multiple tests](documentation/stats.md#multitest). |
| How long until a participant reaches a milestone? | Use [survival analysis](documentation/stats.md#survive) for time to an event, including milestones known only to have occurred between visits. |
| Do digital tests and scans add information to clinical scores? | Align smartphone summaries or [imaging features](#from-scans-to-a-visit-table) with visits, then [compare models](documentation/experiment.md#prediction) on the same held-out participants. |

## Get started

The examples use Bash on Linux or WSL and [uv](https://docs.astral.sh/uv/). Clone PIE once,
then run the commands for your analysis from the repository root.

```bash
git clone https://github.com/MJFF-ResearchCommunity/PIE.git
cd PIE
```

[Run a clinical example](#compare-visits-in-any-cohort), [explore four years of simulated visits](#four-years-of-follow-up) or [open a scan](#try-brain-explorer).
The clinical and imaging examples use separate Python environments.

## Try Brain Explorer

Start with **open data**. You can inspect a PET scan, step through resting-state fMRI and
explore a head CT without a PPMI account, a FastSurfer installation or a dedicated GPU.
The viewer runs locally in a WebGL2 browser.

Install Node.js 22 and npm for the viewer frontend.

```bash
uv venv --python 3.12 .venv-viewer
uv pip install --python .venv-viewer/bin/python -r pie/imaging/viewer/requirements.txt
npm --prefix brain-viewer ci
npm --prefix brain-viewer run build
.venv-viewer/bin/python scripts/fetch_viewer_examples.py --no-dwi
.venv-viewer/bin/python -m pie.imaging.viewer serve --manifest Imaging/examples/manifest.json
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). Choose **OpenNeuro ds005892 → fMRI → Axial**,
click a voxel and press **Play**. The trace follows the signal at that location through
200 frames, two seconds apart. This view shows raw signal. Testing for activation requires a separate analysis.

<p align="center">
  <img src="assets/screenshots/anatomy-panel.png" width="48%" alt="Brain Explorer shows the estimated caudate and putamen outlines on three linked MRI slices beside a 3D view">
  <img src="assets/screenshots/fmri-panel.png" width="48%" alt="Brain Explorer displays a resting fMRI frame, playback controls and the raw signal trace for the selected voxel">
</p>

**Left** · After [segmentation](#analyze-scans), select **Show MRI + structures → Review boundaries on MRI slices**
to check the outlines against the original scan. **Right** · The fMRI workbench is available in the quick start.

The fetch script verifies file hashes and writes `manifest.json` and `ATTRIBUTION.md` under
`Imaging/examples/`. The viewer also indexes existing PIE outputs in the checkout.
Use a separate checkout for public demos if you work with restricted data.

[Open your own scans](documentation/brain_viewer.md#browser-import) · [Compare visits](documentation/brain_viewer.md#compare-visits) · [Inspect fMRI](documentation/fmri_viewer.md) · [Viewer notebook](walkthroughs/brain_viewer.ipynb)

## Analyze scans

Use the full imaging environment for segmentation and quantitative analysis. The setup script
creates `venv_imaging` and checks out the FastSurfer revision used in PIE's validation studies.
Use `cpu` as below or `cu128` for a compatible CUDA installation.

```bash
bash scripts/setup_imaging.sh cpu
uv pip install --python venv_imaging/bin/python -r pie/imaging/viewer/requirements.txt
venv_imaging/bin/python scripts/fetch_viewer_examples.py
```

This adds diffusion MRI processing to the example bundle. To reproduce the anatomical views,
run the **first FastSurfer command** printed by the fetch script, for the ds005892 T1.
The optional second command segments the MNI152 template for group maps. Each command
changes directories. Return to the repository root, rerun the fetch script to register
the new scans, then restart the viewer from the quick start.

### Choose a measurement

| Data | What PIE can compute | Where to start |
| --- | --- | --- |
| T1 MRI | Regional volumes, head-size adjustment, normative scores and measurements across visits | [Structural MRI](documentation/imaging.md) · [Quality review](documentation/t1_reliability.md) |
| Diffusion MRI | Fractional anisotropy, mean diffusivity, tract summaries and free-water estimates | [Diffusion methods](documentation/imaging_dwi.md) · [Repeat scans](documentation/research/README.md#diffusion-mri-and-free-water) |
| Neuromelanin MRI and DaTscan SPECT | Nigral contrast and volume, striatal binding ratios and asymmetry | [Neuromelanin and DaTscan](documentation/imaging_nm_datscan.md) |
| PET | Tracer-specific measurements for AV-133, SV2A and PI-2620 | [PET analysis](pie/imaging/pet.py) |
| FLAIR MRI | White matter hyperintensity burden and lesion masks | [FLAIR methods](documentation/imaging.md#flair-white-matter-hyperintensities-flairpy) |
| Resting-state fMRI | Motion checks, parcel and seed connectivity, and basal ganglia networks | [BIDS, fMRIPrep and XCP-D](documentation/fmriprep.md) |

### From scans to a visit table

For a PPMI study, put the clinical download in `PPMI/` and the LONI image archives in
`Imaging/`. Replace the example filenames below with your collection's files.
For [other cohorts and BIDS datasets](documentation/imaging.md#other-cohorts-adni-any-loni-project-bids-cohortspy), see the imaging guide.
The [imaging notebook](walkthroughs/imaging_features.ipynb) walks through session selection,
conversion, segmentation and visit matching.

```bash
venv_imaging/bin/python -m pie.imaging.run --device cpu \
  --zips Imaging/MRI_First_Study.zip Imaging/MRI_First_Study_dataset.zip \
  --loni-csv Imaging/MRI_First_Study.csv \
  --ida-metadata Imaging/MRI_First_Study_IDA_Metadata.zip \
  --ppmi-dir PPMI --work-dir Imaging/derived
```

The T1 run writes `Imaging/derived/fastsurfer_idps.csv`. With the processed outputs in place,
use the imaging environment to review which measurements are available at each visit.

```python
from pie.imaging.manifest import assemble_features, t1_visits

visits = assemble_features("Imaging/derived", per_visit=True)
print(visits.filter(regex="_qc_pass$").sum())  # counts passing each quality check

timeline = t1_visits("Imaging/derived")
print(timeline["scanner_changed_since_bl"].value_counts(dropna=False))
```

By default, `assemble_features` returns one row per participant. With `per_visit=True` it
returns one per T1 session. Failed measurements are blanked and the quality flags stay
in the table. Check acquisition dates, scanner changes and the reference T1 before
interpreting differences over time. [Feature assembly](documentation/imaging.md#manifest-feature-assembly-and-qc-galleries) · [Scanner calibration](documentation/volume_combat.md)

### Map regional results back to anatomy

![Three orthogonal views of synthetic group effect sizes on the MNI152 template, with a symmetric color scale from negative blue to positive yellow](assets/screenshots/regional-effects.png)

The [regional effect maps notebook](walkthroughs/region_effect_maps.ipynb) generates this figure
from **synthetic groups**. Each colored region has one effect size. Blue and yellow show
opposite directions of the group difference. The notebook uses the same map for the viewer
overlay and the exported figure. [Map inputs, thresholds and alignment checks](documentation/brain_viewer.md#statistic-maps)

## Work with clinical data

### Four years of follow-up

If a group's average motor score rises, how many people actually scored higher?
In this **synthetic cohort of 480 people**, the mean rose by 10.3 points over four years.
Individual scores rose for 436 people, fell for 34 and stayed the same for 10.

<p align="center">
  <a href="assets/figures/motor-scores.png"><img src="assets/figures/motor-scores.png" width="408" alt="Five overlapping distributions of simulated MDS-UPDRS Part III scores. The mean rises from 17.7 at baseline to 27.9 at year four."></a>
  <a href="assets/figures/stage-flow.png"><img src="assets/figures/stage-flow.png" width="408" alt="Simulated Hoehn and Yahr stage transitions. Stage 1 goes from 237 to 57 people, stage 2 from 219 to 198 and stage 3 from 24 to 225."></a>
</p>

Each ridge shows the distribution of motor scores at one visit. White dots mark the means.
In the stage diagram, ribbon width shows how many people moved between stages or stayed
in the same stage. Each ribbon takes its color from the stage at the start of the interval.

<p align="center">
  <a href="assets/figures/symptom-links.png"><img src="assets/figures/symptom-links.png" width="408" alt="Year-four symptom correlations. The strongest positive pairs are anxiety and low mood, sleep and fatigue, and gait and balance."></a>
  <a href="assets/figures/tapping.png"><img src="assets/figures/tapping.png" width="408" alt="Simulated ten-second finger tapping counts plotted against motor scores at year four. The Spearman correlation is −0.64."></a>
</p>

Which symptom scores go together at year four? Anxiety and low mood share the strongest
link in the simulation (ρ = 0.58). Wider links indicate stronger [Spearman correlations](documentation/stats.md#correlate).
The scatterplot pairs each person's motor score with a ten-second phone tapping test.
Warmer colors and inner contours show where more observations fall.

The [plotting example](walkthroughs/clinical_figures.py) uses `pie.stats` for the analysis
and Matplotlib for the charts. The relationships come from the simulation. All four figures use fictional data.

<details>
<summary>Reproduce the four figures</summary>

Use the [clinical environment](#compare-visits-in-any-cohort) and run these commands from the
repository root. The script reads no study files and writes four PNGs to `output/clinical-figures/`.

```bash
uv pip install --python .venv/bin/python matplotlib
.venv/bin/python -m walkthroughs.clinical_figures
```

</details>

### Compare visits in any cohort

How much did motor and sleepiness scores change in a year? This example uses **synthetic data**
and runs without scans or a PPMI account. From the [repository root](#get-started),
create a separate Python environment for table analysis.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pandas scipy==1.17.1 statsmodels
source .venv/bin/activate
```

```python
import pandas as pd
from pie import stats

scores = pd.DataFrame({
    "person": ["A", "A", "B", "B", "C", "C"],
    "month": [0, 12, 0, 12, 0, 12],
    "motor": [18, 20, 25, 24, 12, 17],
    "sleepiness": [10, 8, 6, 7, 9, None],
})

for measure in ["motor", "sleepiness"]:
    result = stats.change_from_baseline(
        scores, subject="person", time="month", outcome=measure
    )
    year = result["summary_by_time"][12]
    print(measure, year["n"], year["mean_change"])
```

| Measure | Pairs | Mean change |
| --- | ---: | ---: |
| Motor | 3 | +2.0 points |
| Sleepiness | 2 | −0.5 points |

Each pair consists of one person's baseline and 12-month scores. PIE subtracts the baseline
before averaging the changes. Participant C has no follow-up sleepiness score,
so only their motor scores contribute.

For your own study, replace the sample table with `pd.read_csv("visits.csv")` and supply your
column names. Use one row per person and time point. Set `baseline_time` if your baseline
has a value other than zero. Check [missing data](documentation/stats.md#describe) and choose a [statistical test](documentation/stats.md#which-test-do-i-use)
for your study design. The [experiment guide](documentation/experiment.md) covers cohort rules,
nested model selection and recording the code and inputs behind each analysis.

### Load PPMI tables

The public [PIE-clean](https://github.com/MJFF-ResearchCommunity/PIE-clean) loader reads five core
groups of PPMI study files. Select just the groups you need.

| Loader key | Examples |
| --- | --- |
| `subject_characteristics` | Demographics, family history, genetic variants and cohort history |
| `medical_history` | Diagnoses, medications, vital signs and adverse events |
| `motor_assessments` | MDS-UPDRS, gait and mobility assessments |
| `non_motor_assessments` | Cognition, sleep, mood, smell and autonomic symptoms |
| `biospecimen` | Blood chemistry, CSF and plasma proteins, and metabolomics |

How many people have both a motor examination and a cognitive assessment at
each visit? Put your [authorized download](#data-access-and-attribution) in `PPMI/` with the
[study folders](documentation/data_loader.md) intact. Install the loader in the [clinical environment](#compare-visits-in-any-cohort).

```bash
uv pip install --python .venv/bin/python psutil "pie-clean @ git+https://github.com/MJFF-ResearchCommunity/PIE-clean@main"
```

```python
from pie_clean import DataLoader

measures = DataLoader.load(
    "PPMI",
    modalities=["motor_assessments", "non_motor_assessments"],
    merge_output=True,
)
paired = measures.dropna(subset=["NP3TOT", "MCATOT"])
print(paired.groupby("EVENT_ID")["PATNO"].nunique())
```

The loader matches participants (`PATNO`) and visits (`EVENT_ID`). This counts people with
recorded MDS-UPDRS Part III (`NP3TOT`) and Montreal Cognitive Assessment (`MCATOT`) totals.
Check the form names and missing-value codes in your download before interpreting counts.

**Other PPMI sources** include study enrollment, PPMI Online, remote screening, FOUND
questionnaires, Roche smartphone tests and imaging summary tables. You can read their CSVs
with pandas and use the same statistics functions. Online and clinic visits have different
schedules. Decide how to match dates and summarize repeated tests before combining them.
[Extended folder imports](documentation/data_loader.md#extended-modalities) require a version
of PIE-clean that includes those loaders.

### Compare classifiers

Use the [clinical environment](#compare-visits-in-any-cohort) to train a classifier on a CSV
from **any cohort**. PIE selects features on the training data and keeps each person's visits
together during both the train/test split and cross-validation.

<details>
<summary>Create synthetic.csv to reproduce the example</summary>

These 1,500 fictional participants have simulated scores in standardized units. The code
deliberately shifts some scores between groups to give the models a pattern to find.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
group = rng.integers(0, 2, size=1500)
names = ["Motor", "Sleepiness", "Cognition", "Smell", "Gait", "Mood",
         "Fatigue", "Age", "Anxiety", "Balance", "Memory", "Pain"]
shift = [0.9, 0.7, -0.6, -0.5, 0.4, 0.3, 0.2, 0, 0, 0, 0, 0]
data = rng.normal(size=(len(group), len(names))) + np.outer(group, shift)
study = pd.DataFrame(data, columns=names)
study["PATNO"] = np.arange(len(group))
study["COHORT"] = np.where(group == 0, "Group A", "Group B")
study.to_csv("synthetic.csv", index=False, mode="x")
```

</details>

For your own CSV, replace `synthetic.csv` below. Use `PATNO` for participant IDs, `COHORT`
for class labels and optionally `EVENT_ID` for visits. PIE excludes both IDs from the predictors.
Use complete numeric predictors and remove any columns that reveal the answer.

```bash
uv pip install --python .venv/bin/python endgame-ml==1.3.2 matplotlib seaborn xgboost-cpu lightgbm catboost
.venv/bin/python pie/classification_report.py --input-csv-path synthetic.csv \
  --target-column COHORT --use-feature-selection --output-dir output/study
```

- **[PIE summary](documentation/classifier.md)** · Open `output/study/classification_report.html`
  to compare models and check the selected model's performance on held-out participants.
- **Interactive Endgame report** · Open `output/study/plots/endgame_report.html` to explore
  classification errors, calibration and the trade-off between precision and recall.

#### Train a classifier on PPMI data

For a raw PPMI download, the [full pipeline](documentation/pipeline.md) combines
[table reduction](documentation/data_reducer.md), [feature engineering](documentation/feature_engineer.md),
[feature selection](documentation/feature_selector.md) and classification. It requires Python 3.10 or later. Review the
[leakage exclusions](config/leakage_features.txt) for your prediction target before training.

> **Compatibility** · The [public PIE-clean revision](https://github.com/MJFF-ResearchCommunity/PIE-clean/tree/f38ceea71979930ed3522f6def963d9f99616668)
> exports `ALL_MODALITIES` but lacks `KNOWN_MODALITIES`, which the pipeline imports. The command
> below requires a version that exports both. The direct PPMI import works with the public
> revision. The CSV classifier runs independently of PIE-clean.

```bash
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python pie/pipeline.py --data-dir PPMI --output-dir output/cohort \
  --target-column COHORT --fs-method fdr --fs-param 0.05 --n-models 3 --tune --budget 60
```

Add `--imaging-features Imaging/derived/fastsurfer_idps.csv` to include imaging features.
Open `output/cohort/pipeline_report.html` to review the stages, model comparison and held-out scores.

[Pipeline options and outputs](documentation/pipeline.md) · [Classification notebook](walkthroughs/basic_classification.ipynb)

## Check the evidence

- **Time to diagnosis** · PIE's [survival study](documentation/preregistration_survival_positive_control.md)
  used the interval between the last visit without a diagnosis and the first visit with one.
  The model also accounted for deaths during follow-up.
- **Change over time** · Regional T1 volumes can pass checks on individual scans while changes
  between visits remain uncertain. In PIE's [longitudinal study](documentation/imaging.md#longitudinal-t1-manifestt1_visits),
  the hippocampus met the prespecified criteria and the lateral ventricles failed two.
- **Connectivity** · PIE reproduced the published correlation matrices in a held-out atlas
  comparison. [Repeat-visit reliability](documentation/research/README.md#connectivity-arithmetic-and-repeatability)
  remained low in two small samples.

### Study guides

- **Choosing a measure** · Check the [validation status](documentation/validation.md) for the acquisition, population and intended use.
- **Reviewing a scan** · Inspect [motion and segmentation quality](documentation/t1_reliability.md) and [clinical T1 limitations](documentation/clinical_t1_validation.md).
- **Reproducing a study** · The [measurement studies](documentation/research/README.md) include protocols, aggregate results and failed checks.

## Data access and attribution

PIE ships without PPMI data. [Request access from PPMI](https://www.ppmi-info.org/access-data-specimens/download-data).
Keep restricted participant records, identifiers, image IDs and screenshots out of
commits, examples and issues. Use synthetic data or openly licensed scans for public demonstrations.

Record your download date, for example with the `ppmi_download` argument to
[`provenance.write_manifest`](pie/experiment/provenance.py). Follow the
[PPMI publication policy](https://www.ppmi-info.org/sites/default/files/docs/ppmi-publication-policy.pdf)
for manuscript review, acknowledgments and the resource identifier `RRID:SCR_006431`.

### Image sources

The Brain Explorer captures use three CC0 datasets from OpenNeuro.

- **T1 MRI and resting fMRI** · [Kemp et al., ds005892](https://doi.org/10.18112/openneuro.ds005892.v1.0.0), funded by The Michael J. Fox Foundation. Both scans come from the same participant with Parkinson's and mild cognitive impairment.
- **PET** · [Volpi et al., ds006917](https://doi.org/10.18112/openneuro.ds006917.v1.0.2). The image shows [¹⁸F]FE-PE2I uptake in a healthy volunteer.
- **Diffusion MRI** · [Day et al., ds001907](https://doi.org/10.18112/openneuro.ds001907.v3.2.0). The image shows fractional anisotropy over the mean b0 in a healthy older volunteer.

The synthetic regional map uses the MNI152NLin2009cAsym template from
[TemplateFlow](https://doi.org/10.1038/s41592-022-01681-2).
[Atlas citation](https://doi.org/10.1016/j.neuroimage.2010.07.033) · [McGill license](assets/screenshots/MNI152-LICENSE.txt) · [Example data credits](documentation/brain_viewer.md#example-data-attribution-and-licences)

## Cite and contribute

Cite the release or commit you used and the tools your analysis ran.
GitHub's **Cite this repository** menu reads [CITATION.cff](CITATION.cff).

> Hamilton, C. R., Catterson, V. & Michael J. Fox Foundation Research Community Data Modality and
> Methodology Task Force. Parkinson's Insight Engine (PIE): an imaging and analysis library for the
> Parkinson's Progression Markers Initiative. [GitHub](https://github.com/MJFF-ResearchCommunity/PIE).

To contribute, fork the repository, create a branch, add tests for your changes and run the
[relevant suites](documentation/README.md#tests) before opening a pull request.

**Contributors** · Cameron Hamilton and Victoria Catterson<br>
**License** · [MIT](LICENSE)<br>
**Contact** · [Cameron@AllianceAI.co](mailto:Cameron@AllianceAI.co)
