# Search and source verification

21 December 2026. We searched for two kinds of independent evidence. For the anatomy question, an expert outline must be paired with the image on which it was drawn. For the acquisition question, the same person must have repeat scans with the measured 500 and 1,500 s/mm² shells. Confirmatory free-water testing additionally requires the prespecified sampling and correction inputs. A repeat-scan study and a separate manual atlas cannot establish that the same tissue was measured in a person.

## How we found the independent repeat cohort

The [earlier screen](../freewater_reference_design/README.md) sampled b-value tables across 553 OpenNeuro studies from a 1,987-record catalog. It looked for both bands in one table. Some scanners store each diffusion sequence in a separate series. We revisited all ten studies in that screen with measurements in both bands anywhere among their sampled tables. We enumerated all subject-level files ending in `.bval` or `.bvals` in the locked public listings of these ten releases. We verified each distinct file content by size and provider MD5. Cached tables with identical hashes were counted at every listed path.

| OpenNeuro study | Files | Distinct tables | Files with both bands | IDs with both bands in at least two session folders |
| --- | ---: | ---: | ---: | ---: |
| [ds001499](https://openneuro.org/datasets/ds001499) | 4 | 3 | 3 | 0 |
| [ds004024](https://openneuro.org/datasets/ds004024) | 7 | 7 | 7 | 0 |
| [ds004305](https://openneuro.org/datasets/ds004305) | 64 | 2 | 32 | 0 |
| [ds004498](https://openneuro.org/datasets/ds004498) | 21 | 6 | 8 | 1 |
| [ds004710](https://openneuro.org/datasets/ds004710) | 5 | 5 | 0 | 0 |
| [ds005360](https://doi.org/10.18112/openneuro.ds005360.v1.0.1) | 528 | 8 | 0 | 22 |
| [ds005664](https://doi.org/10.18112/openneuro.ds005664.v1.1.2) | 151 | 7 | 15 | 9 |
| [ds006072](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) | 188 | 3 | 94 | 11 |
| [ds006445](https://openneuro.org/datasets/ds006445) | 496 | 8 | 0 | 0 |
| [ds008162](https://openneuro.org/datasets/ds008162) | 110 | 3 | 71 | 0 |
| Total | 1,574 | 52 within-study counts | 230 | — |

A band was present if any measurement was within 50 s/mm² of its target. The last column counts folder identifiers, excludes explicitly spherical files and requires two session folders containing both bands. It can include aliases, replication IDs and multiple protocols. It cannot establish independent participants, compatible settings or eligible repeats. Some files include nonhuman or pediatric data. No single table met even the preliminary count requirement of ≥32 measurements per band and two true zeros. Different acquisitions were never added to satisfy that requirement. The search does not cover every possible archive, inherited table, alternate encoding or unpublished acquisition.

- **Hormone Health Study.** The [release and acquisition description](https://github.com/OpenNeuroDatasets/ds005360) document 22 participants with three sessions. Each session includes four linear and four spherical diffusion series. All 66 have the two relevant linear series. The protocol has one b0 in the low series and only six directions at 500, so the full design and the existing minimum for the single-reference fitter cannot be met. The two separate linear series support a technical signal assessment.
- **Earlier participants.** The [precision functional mapping release](https://doi.org/10.18112/openneuro.ds006072.v1.2.0) contains original and replication identifiers and some duplicated runs. We checked the session table and file hashes and retained two unused visits per original participant. The [San Diego traveling study](https://doi.org/10.18112/openneuro.ds005664.v1.1.2) was already examined. Combining settings from different protocols in the same session could fabricate apparent sampling density.
- **Other leads.** [MICRA](https://pmc.ncbi.nlm.nih.gov/articles/PMC7779421/) has repeated scans and a 500 shell but uses 1,200 and then 2,400. The [brain and spinal cord release](https://doi.org/10.5281/zenodo.15512428) includes repeat participants and reverse encoding, but the [published protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC11870568/) goes from 1,000 to 2,000. Neither provides the target high shell.

## Additional search for missed protocols

We then audited all subject b-value files in 26 further releases. Thirteen had at least 32 observations in one target band in an earlier sample. The other thirteen reached the earlier cap of 16 files. The same eligibility rules applied. None of their 7,271 paths contained both bands or had both in one identified session across nonspherical files. Across both screens there were 8,845 paths and 1,012 distinct file contents. A single file can appear at hundreds of paths. The screening counts are neither independent observations nor a count of people.

| Additional OpenNeuro study | Files | Distinct tables within study |
| --- | ---: | ---: |
| [ds001021](https://openneuro.org/datasets/ds001021) | 1 | 1 |
| [ds002634](https://openneuro.org/datasets/ds002634) | 40 | 17 |
| [ds003872](https://openneuro.org/datasets/ds003872) | 56 | 18 |
| [ds003988](https://openneuro.org/datasets/ds003988) | 56 | 18 |
| [ds004161](https://openneuro.org/datasets/ds004161) | 96 | 41 |
| [ds004299](https://openneuro.org/datasets/ds004299) | 978 | 64 |
| [ds004884](https://openneuro.org/datasets/ds004884) | 2,089 | 192 |
| [ds004958](https://openneuro.org/datasets/ds004958) | 33 | 30 |
| [ds005026](https://openneuro.org/datasets/ds005026) | 82 | 1 |
| [ds005431](https://openneuro.org/datasets/ds005431) | 52 | 34 |
| [ds005572](https://openneuro.org/datasets/ds005572) | 96 | 1 |
| [ds005713](https://openneuro.org/datasets/ds005713) | 945 | 4 |
| [ds005874](https://openneuro.org/datasets/ds005874) | 232 | 22 |
| [ds006148](https://openneuro.org/datasets/ds006148) | 478 | 142 |
| [ds006169](https://openneuro.org/datasets/ds006169) | 225 | 183 |
| [ds006181](https://openneuro.org/datasets/ds006181) | 5 | 5 |
| [ds006395](https://openneuro.org/datasets/ds006395) | 182 | 20 |
| [ds006837](https://openneuro.org/datasets/ds006837) | 123 | 2 |
| [ds007036](https://openneuro.org/datasets/ds007036) | 94 | 38 |
| [ds007283](https://openneuro.org/datasets/ds007283) | 34 | 28 |
| [ds007345](https://openneuro.org/datasets/ds007345) | 228 | 2 |
| [ds007739](https://openneuro.org/datasets/ds007739) | 10 | 5 |
| [ds007908](https://openneuro.org/datasets/ds007908) | 106 | 3 |
| [ds008771](https://openneuro.org/datasets/ds008771) | 180 | 32 |
| [ds008783](https://openneuro.org/datasets/ds008783) | 812 | 100 |
| [ds009181](https://openneuro.org/datasets/ds009181) | 38 | 30 |
| Total | 7,271 | 1,033 within-study counts |

Of the 230 paths with both bands across the two screens, 32 had at least 32 measurements in each band. All 32 came from the [rat study ds004305](https://doi.org/10.18112/openneuro.ds004305.v1.0.3) and had no exact zero in the table. Among tables with at least two true zero measurements, the largest count in the less sampled band was 15. A large absolute file count consequently supplies little evidence about the target human acquisition.

## Manual anatomy

- **Independent people.** [Alkemade and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC8741717/) supplied three randomly selected examples with multiple native contrasts and manual delineations in a [companion Figshare release](https://doi.org/10.21942/uva.14216504.v2). This separate release contains the paired left and right nigral masks sought in the [AHEAD cohort](https://doi.org/10.1016/j.neuroimage.2020.117200). The authors used QSM for the substantia nigra and derived contrasts from one acquisition. The supplied T1-weighted images make a direct anatomical comparison possible. The protocol paper's multi-reader analysis does not turn the single released mask per side into multiple independent references.
- **Independent templates.** [Xiao and colleagues](https://doi.org/10.1038/s41597-019-0217-0) distributed [native manual subcortical segmentations and matching T1 templates](https://doi.org/10.18112/openneuro.ds002016.v1.0.0). Their [ICBM152 2009b](https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/) symmetric and asymmetric variants have separate left and right whole-nigra labels, including anterior tissue. These are independent drawings relative to PIE's model development. Both represent the same source population. Neither is a posterior mask drawn on a person's diffusion image.
- **Previously used.** [Ruijin PDCADxFoundation](https://doi.org/10.5281/zenodo.15094607) supplied the original model development and earlier validation data. We did not reuse those validation outcomes as external evidence.
- **Alternative references checked.** The [AHEAD parcellation release](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319765/) describes shared scan contrasts and population maps. The three hand-labeled cases were identified through the separate manual delineation paper above. [sTHOMAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC12455863/) explicitly omits the substantia nigra. The [Latvian measurement dataset](https://doi.org/10.48510/FK2/JUGRFB) lists a measurements table and documentation. The [Liu et al. study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8287987/) used semiautomatic neuromelanin area measurement. A [public segmentation model](https://github.com/lillepeder/snceg) offers inference code and a mean image. The [ATAG atlas](https://www.nitrc.org/projects/atag) supplies probability maps. The [Biondetti example files](https://github.com/emmabiondetti/substantia-nigra-neuromelanin) include a template and symmetric region definitions. These resources did not supply the required independent posterior outlines.
- **Still needed.** Obtain individually matched, separately drawn left and right posterior labels on the corrected diffusion reference, ideally from two readers blinded to visit, diagnosis, model locations and fractions. Preserve both readers and measure inter-reader agreement. A structural brain mask can test brain coverage only.

## Acknowledgments

We thank the participants and contributing teams. We used Anneke Alkemade, Martijn J. Mulder, Anne Trutti and Birte Forstmann's [Manual Delineation approaches for direct imaging of the subcortex, version 2](https://doi.org/10.21942/uva.14216504.v2) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We combined paired masks on their original grid for scoring and report aggregate derived results. The Hormone Health Study requests acknowledgment of V. Babenko (2023), *Dynamic Allostatic Modulation During Appraisal, Cognitive Challenge, and Across the Menstrual Cycle*, doctoral dissertation, University of California, Santa Barbara, ProQuest 30246092, and [Rizor, Babenko and colleagues (2024)](https://doi.org/10.1002/hbm.26785). The precision functional mapping data were provided by Subramanian and colleagues and described by [Siegel et al. (2024)](https://doi.org/10.1038/s41586-024-07624-5). We credit Xiao, Lau, Anderson, DeKraker, Collins, Peters and Khan for the reference drawings. The ICBM templates are copyright 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University. No images, learned weights or participant-level data are distributed here.
