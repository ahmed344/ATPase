# ATPase muscle biopsy analysis

The ASCC3 workflow measures individual muscle fiber profiles in calibrated Fast Myo section crops. Run the commands below from the repository root in the project dev container.

## Run the pipeline

| Command | Input and output |
|---|---|
| `python cropping.py` | Optional. Reads NDPI slides in `Raw/` and writes section pyramids into a fresh `Processed_new/`. The study already has section crops in `Processed/`. |
| `python analyze_fast_myo.py` | Measures the processed Fast Myo sections and applies the saved adjudications in the configured analysis directory. |
| `python type_fast_myo.py` | Types the reviewed baseline profiles by local green intensity. |
| `python color_fast_myo.py` | Produces the cohort color report using the reviewed baseline, C1 pilot decisions, and cohort color review. |
| `python native_myo_cohort.py prepare-cohort` | Prepares native masks with the frozen search selection. |
| `python native_myo_cohort.py finish-cohort` | Publishes native masks, morphology, fiber types and the cohort report after the pending visual decisions have been recorded. |
| `python -m experiments.cellpose_sam` | Replays the C1 development search and applies the frozen Cellpose-SAM and watershed comparisons to Fast Myo and H&E, using the mounted study's blinded references. |
| `python analyze_cellpose_sam.py` | Runs the frozen Cellpose model on both stains and publishes automatic section masks, morphology, full previews and person-level summaries. Resumes compatible section checkpoints. |

The default study root is `data/ASCC3_patients/`. Within it, `results/main/` contains the baseline, reviewed segmentation, typing, color, color review, and native cohort. The two C1 pilots and native parameter search are in `results/experiments/`. Each published analysis has a `report.html`. To upgrade an older study tree, run `python -m atpase.migrate_results`. The migration checks for conflicting destinations before renaming directories and can be rerun after interruption.

The paired segmentation report is at `results/main/Cellpose_SAM/report.html` under the study root. Use `python -m experiments.cellpose_sam report` to rebuild it from section checkpoints. Run `python -m experiments.cellpose_sam verify` to check the masks against the source crops, recompute the measurements and replay the historical C1 scores. Cellpose inference requires CUDA and the pinned dependency in the dev-container requirements.

C1 trials, timing, raw review fields and the locked native-coordinate annotations are under `results/experiments/Cellpose_SAM/`. For a fresh replay, choose new `paths.main.cellpose` and `paths.experiments.cellpose_pilot` directories in a copy of the root configuration. Run `python -m experiments.cellpose_sam --config replay.yaml --references data/ASCC3_patients/results/experiments/Cellpose_SAM` to reuse the original blinded marks. The `prepare` and `lock` actions also support creating a new raw-stain review.

### Cellpose-SAM automatic morphology and visual review

Open `results/main/Cellpose_SAM_analysis/report.html` under the mounted study. The primary table for statistical testing is `fibers.csv`. A row is identified by stain, image ID and native mask label. Centroids use level-0 crop pixels. Area is in µm² and minimum Feret diameter is in µm. Each group summary gives one vote to the median measurement of each person within the stain.

The command checks the configured stain-specific parameters against the pilot's `cellpose/frozen.json` files and checks the model checksum and CUDA environment. To start fresh, set `paths.main.cellpose_analysis` to an empty destination in the active configuration. The `infer`, `previews` and `publish` actions run individual stages. Each section's `panels/overview_full.jpg` uses the v2 display grid. The eligibility step measures the largest connected component of each stitched candidate. The accepted and excluded OME-TIFF masks preserve the native labels. Match excluded labels to `exclusions.csv` for their eligibility reasons.

Each section's `panels/review_targets.csv` identifies candidates by label, geometry and field or size rank. The mounted review records in `reviewed/inputs/<stain>/<image_id>.json` bind the decisions to the automatic mask and panel checksums. They include one note per field, notes for both size galleries, explicit exclusions by label, and the decision for the other inspected labels. Run `python analyze_cellpose_sam.py review` to apply them. The secondary masks, measurements, decisions and report are under `reviewed/`. The `verify` action remeasures the automatic and published reviewed masks, checks the full previews and report links, compares the automatic cohort with the historical run and checks the archived primary file hashes.

## Configure and test

Edit [config.yaml](config.yaml) to set paths, stain-specific crop detection, segmentation and measurement thresholds, typing criteria, pilot and search settings, and CPU and memory limits. The study root is relative to the YAML file. Input directories and the results root are relative to the study. Main and experimental run directories are relative to the results root. Absolute paths are also supported.

Each command accepts `--config /path/to/config.yaml`. Copy the whole file for a separate experiment. Positional paths and flags such as `--jobs` override the corresponding YAML defaults for that invocation. For example, `python color_fast_myo.py --config config.yaml --jobs 4` uses four section workers. To analyze newly generated crops, set `paths.processed` to the crop output. When changing a native method, select a fresh output directory for the affected stages. Existing native checkpoints record the method and input locations that produced them.

Run the synthetic suite with a single command. The real-data check separately replays C1 in a temporary directory, compares masks and CSVs, and validates the saved cohort and search records.

```bash
python -m unittest discover -s tests -v
python -m tests.verify_study
```

Shared segmentation, measurement, typing, and review routines live in `atpase/`. Pilot and search commands run as modules under `experiments/`. The search requires the frozen development and reserved references described below.

## Hierarchical Bayesian comparison of fiber morphology

The independent analysis in `hierarchical_bayes/` reads the published native fiber labels, section inventory, and completion record. Its [analysis configuration](hierarchical_bayes/config.yaml) uses the study YAML for paths, group membership, specimen colors, and machine limits. The dev container installs the sampler and diagnostics. In an existing Python 3.12 environment, install `python -m pip install -r .devcontainer/bayes-requirements.txt`. This workspace also has a project-local environment ready to use with `source .venv/bin/activate`.

Edit `participants.patients` and `participants.controls` in the analysis configuration to choose who enters all four fits. Each selected person contributes all their sections. `validate` lists the included IDs and results directory. The full cohort uses the configured `output` directory. Each subset gets a sibling directory ending in `_subset_<hash>`, and reordering the same IDs reuses that directory. Older configurations that omit `participants` include the full study cohort.

```bash
python -m hierarchical_bayes validate
python -m hierarchical_bayes run
python -m hierarchical_bayes plot
```

`run` fits four models, resumes compatible saved attempts, and publishes the tables and plots. `plot` regenerates the outputs from saved posterior draws. All three commands accept `--config PATH`. Open `results/main/Fast_Myo_hierarchical_bayes/report.html` under the mounted study for the group and type comparisons, within-person section differences, sampling diagnostics, and predictive checks.

Each fiber contributes a lognormal observation for area or minimum Feret diameter. Sections are nested within people. The all-fiber fits include unresolved calls. The resolved-type fits estimate a patient/control ratio within each type and the ratio of those two ratios. The reported percent change describes the model median. PyMC integrates Gaussian coefficients using the count, mean log measurement, and within-cell sum of squared deviations, an exact factorization of the individual fiber likelihood. The saved traces contain conditional posterior draws of those coefficients. Percent changes, 95% highest-density intervals and posterior probabilities of direction follow the [reference project’s superplot convention](https://github.com/ahmed344/mito-counter/tree/22b9183b20571dbedb15bea8748eba9aafbac0d0/c3_patients).

The typed fits also compare type 1 with type 2 in patients, controls, and the full cohort. A positive change means that the typical type 1 fiber is larger. The combined estimate averages the group log ratios at each posterior draw using the observed numbers of people in each group, then converts to percent change. The three-panel plots show the observed fibers alongside these model estimates. The report and `contrasts.csv` include the 95% highest-density interval, probability of direction, R-hat and both effective sample sizes for each new comparison.

The within-person section figures pool each participant’s fibers in one striped violin or one swarm. Colored bands and points identify each section. Triangles mark section medians and circles mark participant medians. The key beneath each distribution gives the crop coordinates, observed counts, and medians. Sections A and B are ordered by the crop’s top-left slide coordinates, first by y and then by x. The model estimates the percent change in B relative to A for each observed pair. For the full cohort, the report and `section_contrasts.csv` give 36 estimates across both measurements and all three strata. P1 contributes an observed median in each comparison and has a single section.

Sampling warnings trigger increased draws, tuning and target acceptance. An initial fit with systematic predictive tail misses also receives a confirmation run. The report’s chain diagnostics show R-hat, bulk and tail effective sample sizes, energy by chain, posterior densities, trace plots and rank histograms. Its model-fit figures compare observed and replicated distributions by group, then show predictive intervals for each person’s 10th, 50th and 90th percentiles.

The report links full-size PNGs under `figures/super_violins/`, `figures/super_beeswarms/`, and `figures/diagnostics/`.

## Cohort Fast Myo color workflow

Run the C1 method on all processed Fast Myo sections in the study directory.

```bash
python color_fast_myo.py --jobs 4
```

Open `results/main/Fast_Myo_color/report.html` for full-section type overlays, magnified stain comparisons, counts, area and minimum Feret diameter by type. `section_comparison.csv` compares each crop with the previous run. `typed_fibers.csv` and the calibrated masks under `images/<image_id>/` use the same section-specific labels. `sections.csv` records the mask digests and review status. Repeat runs preserve the preceding output in a dated sibling directory.

The workflow uses the reviewed v2 masks to recover traceable outlines, measures signed blue minus red in the eroded interiors, and fits the two existing local neighborhood models. C1 uses its pilot decisions. Elsewhere, previous exclusions with matching geometry (intersection over union ≥ 0.90) carry forward. For changed candidates sharing at least 10% of either outline, `--prepare-review` generates original-stain and old/new outline panels in `results/main/Fast_Myo_color_review/proposals/`. The saved `results/main/Fast_Myo_color_review/decisions.csv` records retain or exclude decisions tied to section, label, centroid, area and diameter. Use `--review-dir` to select another review directory. Individual fiber accuracy has a marked-field audit on the C1 pilot crop.

## Baseline Fast Myo fiber measurements

Run the analysis from the repository root in the project dev container.

```bash
python analyze_fast_myo.py --jobs 4
```

Open `report.html` in the output directory to inspect each section’s segmentation, magnified fields, size distributions and review notes. `fibers.csv` contains one row per measured profile. `sections.csv` gives counts, exclusion reasons, size statistics and within-section coefficients of variation. Each image has its own results, including images from the same slide.

The report links full-resolution section overlays, dark-candidate review panels, and separate vertical box plots for cross-sectional area and minimum Feret diameter. Each box represents one section. Controls C1–C3 use shades of blue. Patients P1, P2, P3 and P10 use shades of orange. In `specimens.csv`, each specimen’s statistics pool its section crops. Group medians and quartiles in `cohort.csv` use one median per specimen. The separately labeled pooled row summarizes all measured profiles.

The analysis uses level 2 of the calibrated RGB pyramid. Local bright ridges and stain transitions separate fiber interiors. Overlapping tiles supply boundary and seed estimates to a section-wide watershed. Weak interfaces between similarly stained regions are merged. Each accepted profile has a positive integer ID in `fibers.ome.tif` matching its CSV label. Centroids use level-0 pixels relative to the crop. Add the two coordinates from the crop filename to locate a centroid on the source slide.

Area is the number of labeled pixels times their calibrated area. Minimum Feret diameter is the smallest width of the profile’s convex hull, calculated after scaling X and Y in micrometers. The coefficient of variation is 100 × sample standard deviation / mean. Histograms use shared bins for each metric with a separate overflow bin.

`interior_green_median` records median smoothed green-channel intensity in the eroded fiber interior. The dark threshold is the section’s 25th percentile across non-border candidates of at least 18 µm². Only candidates in that range can use the relaxed rim test. It requires a median rim-to-center contrast of at least 42 and contrast greater than 8 on at least 88% of perimeter pixels. The original thresholds are 48 and 92%. Both require interior green standard deviation below 32. The `admitted_by_dark_rule` flag identifies measured profiles that needed the relaxation. Intensity is recorded in scanner units for Fast Myo.

The tissue-edge detector combines the stained section footprint with plausible fiber candidates. It estimates glass brightness at the image border and traces each fragment’s external contour after closing narrow gaps. Each point on the perimeter is assigned to the nearest plausible profile in that fragment. This removes one layer, irrespective of individual fiber width. Enclosed gaps and vessels do not create an exterior boundary.

`exclusions.ome.tif` stores candidate rejection reasons. Values 1–7 indicate contact with the crop edge, insufficient resolved area, elongation, disrupted outline, weak boundary evidence, heterogeneous staining, and faint background or debris, respectively. Values 8–11 record visually identified merges, folds or disrupted tissue, longitudinal profiles, and inclusion of non-muscle tissue. Code 12 marks otherwise eligible profiles on the outer tissue layer. Code 13 records incomplete or mistraced outlines identified during review. Zero indicates the absence of a rejected candidate at that pixel. Regions that did not generate a candidate have no positive label in either mask.

Visual review is particularly important for folded tissue, connective tissue, grouped small fibers and regions with faint boundaries. Four sampled fields per section are shown beside the outlines. Enter observations in the `status` and `review_notes` columns of `review.csv` and run the same command with `--report-only` to update the figures and tables. Use `flagged` for sections with unresolved errors. Review notes are tied to the section mask. The stain is recorded as Fast Myo throughout.

The eight largest automatic candidates in each image have a separate review panel and candidate CSV. The completed v2 `adjudications.csv` includes those candidates, every additional interior candidate admitted by the dark rule, and applicable earlier exclusions matched by geometry. Code 0 retains the profile and codes 8–11 or 13 exclude it. These identifiers refer to automatic labels before review. The pipeline checks their original geometry, then regenerates the final mask IDs and measurements together. To reproduce the reviewed measurements in a fresh directory, pass `--adjudications data/ASCC3_patients/results/main/Fast_Myo_analysis_v2/adjudications.csv`. Starting in an empty directory without decisions produces automatic measurements for review. The original run is in `data/ASCC3_patients/results/main/Fast_Myo_analysis/`.

## Baseline Fast Myo fiber typing

Run typing on the reviewed segmentation from the repository root.

```bash
python type_fast_myo.py --jobs 4
```

For this Fast Myo assay, the study interprets locally light profiles as type 1 (slow myosin) and locally dark profiles as type 2 (fast myosin). Each profile is compared with up to 64 and 128 other accepted profiles in the same tissue fragment within 400 µm. Each fit uses the neighbors’ median interior green intensities. A two-population fit with shared variance and freely estimated proportions needs at least 32 neighbors, a BIC improvement of at least 6 over a single normal, and a difference between the two means of at least two shared standard deviations. An assignment needs at least 90% model probability at one supported scale, with agreement in direction from any other supported scale. The smaller qualifying scale takes precedence.

`image_type_summary.csv` contains a row for each image and each of type 1, type 2, and unresolved. Percentages use all accepted profiles in the image. Cross-sectional area (µm²) and minimum Feret diameter (µm) are summarized by mean, sample standard deviation, median, and quartiles. `typed_fibers.csv` retains each reviewed mask label and its original measurements. It also records the call, unresolved reason, neighbor counts, and fit diagnostics at each scale. The local threshold is the intensity where the fitted populations have equal posterior probability. Model confidence is the larger fitted probability at the selected scale.

`report.html` pairs the original stain with type-colored outlines in the segmentation review fields and, where available, a populated field with a high unresolved fraction. It includes the section’s segmentation review notes. Type-specific morphology summarizes the profiles assigned to that type. Read it alongside the unresolved percentage, which can vary substantially between sections.

`all_sections.jpg` shows the 13 typed sections together. Select a section map in the report to open its `images/<image_id>/overview_full.jpg` at the same analysis resolution and image dimensions as the segmentation overview. Cyan outlines mark type 1, orange marks type 2, violet marks unresolved fibers, and gray marks excluded candidates. Numbered boxes locate the original review fields. The box labeled U locates the additional high-unresolved field. The report also links figures for counts and proportions, morphology distributions, and unresolved reasons. To regenerate the figures from saved classifications, add `--figures-only` to the typing command above.

### Single-crop color and detection pilot

The C1 pilot compares the saved calls, local color typing on the original reviewed masks, and local color typing after revised detection. Run it on the requested crop from the repository root.

```bash
python -m experiments.pilot_fast_myo \
  'data/ASCC3_patients/Processed/2024-09-05(scanner)-ASCC3 Fast Myo/C1 P745852 _ 2024-09-05 13.36.15/5504_20512.ome.tiff' \
  data/ASCC3_patients/results/experiments/Fast_Myo_C1_pilot
```

Open the pilot's `report.html` for the aligned fields, full-section overlay, morphology, and visual audit. `fixed_mask_typing.csv` pairs old and new calls by the original label. `typed_fibers.csv` uses the pilot mask labels and records each outline's source, interior blue-minus-red score, local fits, and decision. The color score uses the same neighbor, separation, and probability criteria as the green-channel analysis.

The pilot reads its frozen C1 reference marks and geometry-checked visual decisions from `data/ASCC3_patients/results/experiments/Fast_Myo_C1_pilot/review/`. The data and decisions stay with the mounted study files. Supply a fresh output directory to reproduce the pilot elsewhere. Use `--review-dir` to specify another location for the saved decisions and `--prepare-review` to inspect automatic candidates and the development fields. The reference marks are a direct visual reading of selected fields on this crop.

### C1 native-resolution segmentation

`experiments/highres_fast_myo.py` processes the C1 `5504_20512` crop at pyramid level 0. It compares automatic watershed segmentation at two resolutions, traces thin septa at native resolution, and measures each accepted profile directly from the native mask. It also evaluates a follow-up that uses the reviewed level-2 outlines as seeds where the native outlines disagree. The eight-field audit uses the original C1 landmarks. There is no typing step.

To reproduce the two native runs using the saved visual decisions:

```bash
python -m experiments.highres_fast_myo data/ASCC3_patients --prepare
python -m experiments.highres_fast_myo data/ASCC3_patients --fine-septa
python -m experiments.highres_fast_myo data/ASCC3_patients --prepare-review
python -m experiments.highres_fast_myo data/ASCC3_patients
python -m experiments.highres_fast_myo data/ASCC3_patients --prepare-guided
python -m experiments.highres_fast_myo data/ASCC3_patients --guided
```

The reports, native OME-TIFF masks and measurements are in `results/experiments/Fast_Myo_C1_highres/` and its `guided/` subdirectory under the dataset root. Each field panel places accepted outlines on the same native stain. The two adjudication tables live at `review/decisions.csv` and `review/guided/decisions.csv` within the high-resolution pilot. Their label geometry is checked before publishing the corresponding mask.

### Overnight native-resolution parameter search

The C1 search uses the 85 existing landmarks for development. It compares native watershed and review settings on the whole section and checkpoints each trial under `results/experiments/Fast_Myo_native_search/trials/`. The fixed review data under `results/experiments/Fast_Myo_native_search/reserved/` contain the independently marked raw-stain fields and hand-traced boundaries. The primary landmark comparison uses the inner scoring boxes. An additional wider-box comparison and overlap with all 24 traced outlines are reported separately. The initial design varies six watershed, shape and guidance thresholds. Supplemental experiments vary the green support cutoff, the hue gradient needed for a boundary, and the minimum share of an earlier outline that a single native detection must cover. For dense fields, the search also tests recovery from a second watershed with lower seed prominence. Only unclaimed outlines with sufficient solidity and a continuous bright rim can enter through this step. A further sensitivity test requires the recovered outline to agree at two fixed tissue support thresholds. Four development contours illustrate previously observed mistakes.

```bash
python -m experiments.search_native_fast_myo data/ASCC3_patients
python native_myo_cohort.py data/ASCC3_patients follow
```

The second command can start in a separate terminal while testing runs. It checks the elapsed testing time, prepares the finalist for review, evaluates the frozen settings, and processes the Fast Myo cohort with the selected settings. The review tables bind each stain-based decision to the current section, label, centroid, area, and minimum Feret diameter. The selection, trial scores, saved candidates, and C1 comparisons are linked from `results/experiments/Fast_Myo_native_search/report.html`. Use a saved command from `good_candidates.csv` with `--output /path/to/fresh_directory` to replay a single trial.

The cohort output is `results/main/Fast_Myo_native/`. Segmentation and morphology use native pixels. The typing workflow samples each native fiber label at the registered level-2 stain pixels and uses the existing blue-minus-red classifier. `section_comparison.csv` compares the results with `results/main/Fast_Myo_color/`.
