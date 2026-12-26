# <img src="assets/icon.png" width="46" align="absmiddle" alt=""> Parkinson's Insight Engine (PIE)

PIE pairs a Python library for Parkinson's research with **Brain Explorer**, a local 3D viewer.
Inspect a scan, check a measurement against the anatomy, then link it to clinical assessments
from [PPMI](https://www.ppmi-info.org/) by participant and visit. You can also work with
[other cohorts and BIDS datasets](documentation/imaging.md#other-cohorts-adni-any-loni-project-bids-cohortspy).

[Try Brain Explorer](#try-brain-explorer) · [Analyze scans](#analyze-scans) · [Work with clinical data](#work-with-clinical-data) · [Check the evidence](#check-the-evidence) · [Documentation](documentation/README.md)

![Brain Explorer views from left to right — a 3D T1 MRI, the same brain with the caudate and putamen highlighted, an axial dopamine transporter PET scan and a diffusion MRI fractional anisotropy map](assets/screenshots/open-scans.jpg)

The first two views show the same T1 MRI. Fading the outer anatomy reveals FastSurfer's
estimates of the caudate (blue) and putamen (pink). The PET and diffusion images on the right
come from two other volunteers.
[Image sources](#image-sources)

## Try Brain Explorer

Start with **open data**. You can inspect a PET scan, step through resting-state fMRI and
explore a head CT without a PPMI account, a FastSurfer installation or a dedicated GPU.
The viewer runs locally in a WebGL2 browser.

These commands use Bash on Linux or WSL, [uv](https://docs.astral.sh/uv/), Node.js 22 and npm.
Run the remaining examples from the repository root.

```bash
git clone https://github.com/MJFF-ResearchCommunity/PIE.git
cd PIE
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

PIE requires Python 3.10 or later. For the example below, install just the statistics
dependencies in a separate environment and run Python from the repository root.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pandas scipy statsmodels
source .venv/bin/activate
```

### Compare visits with synthetic data

This example runs without a study download. Each person contributes one baseline score and
one follow-up score. PIE calculates the change for each person before summarizing the group.

```python
import pandas as pd
from pie import stats

scores = pd.DataFrame({
    "person": ["A", "A", "B", "B", "C", "C"],
    "month": [0, 12, 0, 12, 0, 12],
    "motor_score": [18, 20, 25, 24, 12, 17],
})
result = stats.change_from_baseline(scores, subject="person", time="month", outcome="motor_score")
print(result["summary_by_time"][12]["mean_change"])  # 2.0 points
```

See [statistics](documentation/stats.md) for group comparisons, mixed models, survival analysis,
multiple testing, levodopa equivalent daily dose and MDS-UPDRS scoring. The
[experiment guide](documentation/experiment.md) covers cohort definitions, nested model
selection and manifests that record the code and inputs used for a run.

### Train a classifier on PPMI data

[PIE-clean](https://github.com/MJFF-ResearchCommunity/PIE-clean) reads the study tables.
PIE joins them by participant (`PATNO`) and visit (`EVENT_ID`), selects features and compares
models. Review [the leakage exclusions](config/leakage_features.txt) for your target before
training. PIE groups visits by participant when splitting training and test data.

> **Compatibility** · The [public PIE-clean revision](https://github.com/MJFF-ResearchCommunity/PIE-clean/tree/f38ceea71979930ed3522f6def963d9f99616668)
> exports `ALL_MODALITIES` but lacks `KNOWN_MODALITIES`, which the pipeline imports. The command
> below requires a version that exports both. The viewer, imaging and statistics examples
> above run independently of PIE-clean.

```bash
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python pie/pipeline.py --data-dir PPMI --output-dir output/cohort \
  --target-column COHORT --fs-method fdr --fs-param 0.05 --n-models 3 --tune --budget 60
```

Add `--imaging-features Imaging/derived/fastsurfer_idps.csv` to include imaging features.
Open `output/cohort/pipeline_report.html` to review the stages, model comparison and held-out scores.

<details>
<summary>Example classification report using synthetic data</summary>

![Training-set model comparison with the selected classifier highlighted](assets/screenshots/classification_report_leaderboard.png)
![Feature importance scores from the synthetic classification example](assets/screenshots/classification_report_features.png)

</details>

[Pipeline options and outputs](documentation/pipeline.md) · [Classification notebook](walkthroughs/basic_classification.ipynb)

## Check the evidence

Choose a measure for the question you intend to ask. Two examples from PIE's validation work illustrate why.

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
