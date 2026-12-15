# ASCC3 muscle fiber morphology

Cellpose-SAM segments muscle fiber profiles in Fast Myo and H&E section crops. The Bayesian comparison uses the Fast Myo measurements and local stain classifications for morphology, and the verified H&E fiber–nucleus overlaps for nuclear internalization.

Run the commands below from the repository root in the project dev container or the project’s Python environment. Paths beginning with `results/` are relative to the mounted study at `data/ASCC3_patients/`.

## Revised statistical analysis · 15 December 2026

[Open the study overview](data/ASCC3_patients/results/20261215_C2-C3_C5-C6/index.html) or the [staining sensitivity report](data/ASCC3_patients/results/20261215_C2-C3_C5-C6/stain_qc/report.html). The pooled models compare P1, P2, P3 and P10 with C2, C3, C5 and C6. C1 and C4 remain in the full 66-section inventory for validation and QC. C4 was excluded from statistical analysis for insufficient biopsy quality. The existing age-matched comparisons use P3–C3, P1–C2 and P2–C2 and retain their original draws, figures and report.

The revised analysis includes 115,020 Fast Myo profiles in 17 sections. All-fiber models include 7,534 unresolved calls. The primary typed models use 107,486 resolved profiles. The 36 selected H&E sections supply 80,428 evaluable profiles for internalization, 77,761 for central nucleation and 68,750 complete radial measurements. Inspect the predictive checks and the C5 Tissue-2 staining examples before interpreting these results.

The preparation command checks the December 14 input hashes, saves the original metadata and its SHA-256 checksum under `metadata/`, and appends the exclusion to C4 P727061’s Notes once. It checks for unrelated changes before updating the CSV. Both new Bayesian configurations select participants after the complete input checks. They use the archived segmentation, typing, overlap and review records in place. The default commands for the original study remain unchanged.

```bash
D=data/ASCC3_patients/results/20261215_C2-C3_C5-C6
python -m atpase.revised
python -m hierarchical_bayes validate --config "$D/bayes.yaml"
python -m hierarchical_bayes run --config "$D/bayes.yaml"
python -m hierarchical_bayes.stain_sensitivity run --config "$D/sensitivity.yaml"
python -m atpase.revised_report
python -m hierarchical_bayes plot --config "$D/bayes.yaml"
python -m unittest discover -s tests -v
python -m tests.verify_study --config "$D/config.yaml"
python -m tests.verify_age_matched --config "$D/config.yaml"
```

The final plot command adds links back to the completed study guide. For a check against saved inputs and posterior draws without recomputing the image classifications, run `python -m tests.verify_revised`. The verifier checks the metadata change, participant and section identities, diagnostic thresholds, predictive tables, plot annotations and local report links. The dated output directory contains the configurations, fit attempts, tables and verification hashes.

## Archived C4–C6 extension · 14 December 2026

[Open the expanded study](data/ASCC3_patients/results/20261214_C4-C6/index.html) or the [Fast Myo staining and classification QC report](data/ASCC3_patients/results/20261214_C4-C6/stain_qc/report.html). All run-specific data, review records, configurations and posterior draws live under the dated directory on the study mount. The default commands below still address the original publication.

The expanded inventory has 22 Fast Myo and 44 H&E sections. C1 is retained for verification. The December 14 pooled models compared four patients with C2 through C6. C4 has no resolved types and just three evaluable H&E profiles. C5 Tissue-2 contains many nucleus-sized objects among type 1 calls. The automatic results preserve these limitations. See the QC report before interpreting the pooled or within-section results. No individual fibers are paired across stains.

Use these commands to check the mounted run. The expanded verifier rechecks the slide inventory, original publication, review hashes, both color scores, model inputs, posterior annotations, gallery files and report links. The crop check independently rebuilds all levels from the scans in temporary storage and compares every JPEG tile. The input verifier uses that proof while the source and crop hashes match.

```bash
R=data/ASCC3_patients/results/20261214_C4-C6
python -m unittest discover -s tests -v
python -m tests.verify_study --staged-he --config "$R/original.yaml"
python -m tests.verify_expanded crops
python -m hierarchical_bayes validate --config "$R/bayes.yaml"
python -m tests.verify_study --config "$R/config.yaml"
python -m tests.verify_age_matched --config "$R/config.yaml"
```

### How the December 14 archive was built

The following build commands describe the historical run with the original metadata snapshot. Use the December 15 commands above for the revised comparison. The archive verifier checks the original metadata checksum and accepts only the documented C4 Notes change in the live file.

Use `python -m atpase.expanded_run STAGE` for the stages in this table. The code targets this specific inventory and checksummed archive. Preserve the signed review inputs with the data. A change to the images or labels requires reviewing the corresponding fields again.

| Stage | Work and review inputs |
|---|---|
| `original` | Bind the historical study to `original.yaml`, seed the separate replay from its signed decisions and point `age.yaml` at the new output. Run `python -m atpase.he_visual_review build --config "$R/original.yaml"` and the staged check above. |
| `segment` | Check all 28 NDPI hashes and the biopsy roster. Apply the six reviewed layouts in `atpase/expanded.py`, excluding HE_1 and duplicate scans. Run the frozen SAM settings on 39 new crops. |
| `panels` | Verify and copy the original checkpoints, apply H&E cleanup and prepare review panels and blinded small-profile sheets. |
| `publish` | Import `readings/panels.tsv` and `readings/small.json`. The latter records exceptions to nuclear staining on each reviewed 512-profile contact sheet. Reconcile against native masks and the original 5,323 decisions. |
| `color-fields` | Score both methods on all Fast Myo profiles, then prepare the randomized neighboring fields, discordant cases and brightness overlays. |
| `color-models` | Read `readings/color.txt`, publish both sets of calls, fit the four morphology models and two log-ratio sensitivity models, investigate C5 and render QC. |
| `defect-fields` | Prepare anonymous H&E overviews and dark-patch candidates for the added sections. |
| `position-fields` | Bind `detector/defect_decisions.json`, run the archived StarDist model and prepare score-hidden position fields. Verify the original 14 sections from both native label rasters. |
| `measure` | Apply `readings/nuclear.tsv` and `readings/polygons.json`, remeasure new overlaps, verify exclusions and prepare the anonymous audit sheets. |
| `positions` | Merge `readings/audit.txt` with the original audit by anonymous image hash, then publish and check all 44 sections. |

The primary assignments use local blue minus red. The sensitivity assignments use the median pixel log ratio `log((B+1)/(R+1))` on the same eroded interiors. Both keep every ambiguous call and reason. Empty sections remain in the inventory and have no likelihood contribution for an outcome with no eligible observations. The strict prevalence models use minimum ratios below 0.25 and 0.75. The native overlap archive retains its original scoring convention.

The final commands use compatible saved attempts when available. The age-matched refits read the original verified measurements. Verification checks those selected inputs against the expanded archive. The last plot step adds links to the completed study guide.

```bash
python -m tests.verify_expanded inputs
python -m hierarchical_bayes.age_matched run --config "$R/age.yaml"
python -m hierarchical_bayes run --config "$R/bayes.yaml"
python -m atpase.stain_report
python -m atpase.expanded_report
python -m hierarchical_bayes plot --config "$R/bayes.yaml"
python -m tests.verify_expanded reports
python -m tests.verify_age_matched --config "$R/config.yaml"
```

## Original study commands

| Command | Result |
|---|---|
| `python cropping.py` | Optional. Crop whole sections from the NDPI scans in `Raw/` into a fresh `Processed_new/`. The published analysis uses the pyramids in `Processed/`. |
| `python analyze_cellpose_sam.py` | Apply each stain’s frozen SAM settings, then publish the masks, measurements, previews and summaries under `results/main/Cellpose_SAM_analysis/`. |
| `python analyze_cellpose_sam.py review` | Apply the signed visual decisions to a secondary copy under `reviewed/`. |
| `python analyze_cellpose_sam.py verify` | Check source and publication hashes, remeasure the native labels, and verify overlay registration, review decisions and report links. |
| `python type_fast_myo.py` | Classify all accepted primary Fast Myo labels and publish `typed_fibers.csv` and `provenance.json` in `results/main/Cellpose_SAM_fast_myo_typing/`. Use `--jobs N` to process sections concurrently. |
| `python -m atpase.section_overviews` | After verifying typing and H&E positions, publish the outline, filled and H&E ray galleries and add tissue-named links beside the existing crops. |
| `python -m hierarchical_bayes validate` | Verify all 13 Fast Myo and 14 H&E sections before reporting the selected participants and outcome denominators. |
| `python -m hierarchical_bayes run` | Fit or resume the four Fast Myo morphology models and five H&E nuclear models and publish the linked reports. |
| `python -m hierarchical_bayes plot` | Regenerate contrasts, participant estimates, predictive checks and figures from the saved draws. |
| `python -m hierarchical_bayes.age_matched validate` | Check study inputs, ages and eligible fiber counts for P3–C3, P1–C2 and P2–C2. |
| `python -m hierarchical_bayes.age_matched run` | Fit or resume each pair independently with fibers nested directly in tissues. Publish the age-matched report, tables and figures. |
| `python -m hierarchical_bayes.age_matched plot` | Rebuild the age-matched report and plots from the saved pairwise draws. |

The age-matched analysis estimates differences between the named biopsies. The older-age panels show C2 once and give each patient its own posterior annotation. The report includes all-fiber and type-specific morphology, internalized and central nuclear prevalence, and minimum radial ratio. [Open the age-matched report](data/ASCC3_patients/results/main/Cellpose_SAM_age_matched/report.html).

Run `python -m tests.verify_age_matched` to reconcile all 27 estimates and their figure annotations with the saved pairwise draws and tissue counts.

The root [study configuration](config.yaml) defines paths, stain-specific parameters, the specimen registry and CPU and memory budgets. Cropping, SAM morphology, typing and experiment commands accept `--config PATH`. The Bayesian commands accept their own [analysis configuration](hierarchical_bayes/config.yaml), which points to the study configuration. Choose a fresh destination for a changed segmentation run. New Cellpose-SAM inference requires CUDA and its frozen model environment.

## Masks, measurements and typing

Crop names follow `Tissue-N_x_y.ome.tiff`. Each slide starts at Tissue-1, ordered by the top edge of the crop and then its left edge in level-0 pixels. Participant and stain identify the slide in the figures. The primary tables retain the original coordinate-based image IDs for joins and verification.

Each thumbnail opens the full section at the configured display resolution. H&E rays show every scored assignment below the internalization cutoff. White marks the boundary radius and yellow marks the distance to the clipped nucleus. [Fast Myo fiber-type gallery](data/ASCC3_patients/results/main/Cellpose_SAM_fast_myo_typing/overviews/index.html) · [H&E nuclear-position gallery](data/ASCC3_patients/results/main/HE_StarDist_nuclear_internalization/overviews/index.html).

The morphology report is `results/main/Cellpose_SAM_analysis/report.html`. In its `fibers.csv`, the identity of a profile is the combination of stain, image ID and native mask label. Label numbers can have gaps. Centroids use level-0 crop pixels. Area (µm²) and minimum Feret diameter (µm) use the calibrated native pixel footprint. The accepted and excluded OME-TIFF masks retain the original label values. The section’s `exclusions.csv` records the reason for each automatic exclusion.

The `infer`, `previews` and `publish` actions run individual morphology stages. Each section’s `panels/` contains the registered full preview, fields, size galleries and `review_targets.csv`. The decisions in `reviewed/inputs/` identify the inspected labels and bind them to the automatic mask and panel checksums.

The report opens with the reviewed H&E overviews for all 14 sections. Cyan outlines show retained fibers and orange outlines show exclusions. Each section links to its automatic overview and measurements, reviewed mask, decisions and paired stain fields. The report includes counts by section and source slide. Whole fibers without an original mask, particularly in C3 and P3, remain outside these measurements.

The first H&E cleanup screened profiles up to 200 µm² and retained 93,322 automatic profiles. The stronger screen applies below 75 µm² on the registered level-2 stain. It requires median core red ≤150 and red minus blue ≤35, with a surrounding 3 µm ring higher by ≥18 in red and ≥8 in red minus blue. The original larger-profile and debris criteria also apply. The stronger rule flags 3,731 additional profiles, leaving 89,591 automatic profiles. Native-image AI review of all 5,323 candidates identified 4,182 artifacts, retained 1,131 ambiguous profiles and retained 10 with a distinct whole-fiber boundary. Together with the prior signed exclusions outside this range, the reviewed masks retain 89,085 profiles.

The 93,322-profile automatic publication and its original visual decisions are archived in `results/main/Cellpose_SAM_analysis_before_HE_small_profile_review/`. The earlier 121,830-profile publication is in `results/main/Cellpose_SAM_analysis_before_HE_cleanup/` and supplies the original Fast Myo typing and posterior input hashes.

To reproduce the small-profile review from its archived predecessor, set `paths.main.sam_he_review_stage` to a fresh directory. Run `python -m atpase.he_visual_review prepare` to freeze the labels and create numbered paired native crops in `reviewed/small_profiles/sheets/`. Record a sheet with `python -m atpase.he_visual_review record --sheet NUMBER --codes CODES --reviewer NAME`. Use one code per pair in reading order. Codes are `n` for nucleus, `d` for debris, `i` for internal fragment, `f` for a distinct fiber and `a` for ambiguous retained. For an exact replay, copy the published `reviewed/small_profiles/` directory, which includes the original blinded sheets and signed decisions, to the stage's `reviewed/` directory. Run `python -m atpase.he_visual_review build`, the unit suite, and `python -m tests.verify_study --staged-he` before promoting the stage. The H&E workflow and mounted-study verification accept `--config PATH` for an alternate study configuration.

For typing, the level-2 RGB stain and the native labels share the crop origin and integer pyramid stride. Within each label, the classifier takes the median of signed blue minus red after a 2 µm erosion, using the sampled profile if erosion removes its interior. Each fit uses up to 64 or 128 other fibers within 400 µm in the same tissue fragment. A two-population fit requires at least 32 neighbors, a BIC gain of 6, and separation of two shared standard deviations. A call requires probability of at least 0.90 with agreement in direction across supported scales. Under the study’s fast-myosin interpretation, locally light profiles are type 1 and locally dark profiles are type 2. Unresolved rows retain their native morphology and record the reason, including absence from the sampled grid.

The typing provenance records classifier settings, source and mask hashes, registration, and the published table hashes. The Bayesian reader checks the typing table against the primary morphology by image ID and label before selecting participants.

## Bayesian comparison

The C2/C3 morphology comparison uses 105,914 Fast Myo fibers across 11 sections. P1, P2, P3 and P10 contribute 77,902 fibers, and controls C2 and C3 contribute 28,012. The all-fiber fits include 5,576 unresolved calls. The resolved-type fits use 100,338 fibers. [Open the C2/C3 report](data/ASCC3_patients/results/main/Cellpose_SAM_Fast_Myo_hierarchical_bayes_subset_c2ff767025fd/report.html).

The same six people contribute 12 H&E sections. At the 0.75 radial cutoff, 14,398 of 62,465 evaluable fibers contain an internalized nucleus. The binomial model includes readable zero-nucleus fibers as negative. The beta model uses the minimum ratio in each of 53,203 fibers with complete position calls and a scored nucleus. At every posterior draw, each section receives equal weight within its participant and each participant receives equal weight within their group. Both models estimate differences for these six people.

The maps and prevalence plots use radial ratios strictly below 0.25 for central nuclei and strictly below 0.75 for internalized nuclei, including central nuclei. The publication checks the positive and evaluable counts for every section against the fitted models. No scored overlap is exactly at either boundary in the mounted study. Across the 12 selected sections, 3,161 of 60,206 evaluable fibers qualify as central (5.25%). Another 15,622 fibers have unresolved positions without a confirmed central nucleus, and 357 fibers are QC-excluded. The central-nucleation chart shows observed counts and the fitted patient-minus-control difference in percentage points. Superplot annotations give the posterior median difference, the 95% highest-density interval in dark blue, and the probability of the more likely direction (pd). The H&E report links the estimates, draws and section-level predictive checks.

The nuclear report includes prevalence refits at cutoffs 0.70 and 0.80 and participant bounds for the 13,363 indeterminate fibers at the primary cutoff. Across 53,203 eligible fibers, the fitted difference in mean minimum radial ratio between patients and controls was −0.068 (95% HDI −0.073 to −0.063), placing the innermost scored nucleus closer to the fiber center in the patient biopsies as observed. The model missed the distribution tails. All 12 observed participant tail quantiles (the 10th and 90th percentiles for each person) fell outside their 95% predictive intervals. The `he_nuclear/checkpoints/` directory binds the H&E draws to the verified publication, roster, settings, model code and software versions. [Open the H&E Bayesian report](data/ASCC3_patients/results/main/Cellpose_SAM_Fast_Myo_hierarchical_bayes_subset_c2ff767025fd/he_nuclear/report.html).

Each metric has two lognormal models. Section effects are nested within people, who provide biological replication. Resolved-type fits estimate patient–control differences within each type and the group-by-type interaction. The report also gives type 1 versus type 2 contrasts and within-person section differences. Percent changes refer to model medians and are accompanied by 95% highest-density intervals.

All four C2/C3 fits passed the chain diagnostics after a longer run to check predictive discrepancies. For both area and minimum Feret diameter, the all-fiber models missed the observed 10th and 90th percentiles for all six people. In the resolved-type fits, 22 of 24 observed tail percentiles for area and 23 of 24 for minimum Feret diameter fell outside their 95% predictive intervals.

Edit `participants` in the analysis configuration to select another roster. Full-cohort results use the configured output base. Each subset has a roster-specific suffix. Saved fits are bound to the input hashes, typing settings, participant assignments and model configuration. The report links to NetCDF draws, chain diagnostics and posterior predictive checks. The previous comparison and its draws are available in the [C1/C2 report](data/ASCC3_patients/results/main/Cellpose_SAM_Fast_Myo_hierarchical_bayes_subset_73bdeb48ea3a/report.html).

## Development fields and held-out evaluation

Run `python -m experiments.cellpose_sam search` to screen and refine SAM parameters separately on the C1 development fields for each stain. `evaluate` applies the resulting frozen settings to whole sections and scores the reserved and cohort audit fields. `run` performs both stages. Use `--stain 'Fast Myo'` or `--stain 'H&E'` to select one stain. To evaluate the published automatic masks using the original frozen settings, run the following command.

```bash
python -m experiments.cellpose_sam evaluate --published
```

New searches and evaluation tables are under `results/experiments/Cellpose_SAM_development/`. The locked raw-stain annotations and original stain-specific frozen settings are read from `results/experiments/Cellpose_SAM/`. The Fast Myo development landmarks come from `Fast_Myo_C1_pilot/review/`, with outlines and reserved fields in `Fast_Myo_native_search/` alongside that pilot.

## H&E nuclear detection pilot

The pilot compares QuPath watershed with the pretrained StarDist `2D_versatile_he` model across 14 native H&E sections. The outputs and blinded visual reference live in `results/experiments/HE_nuclei_detection/`. The [report](data/ASCC3_patients/results/experiments/HE_nuclei_detection/report.html) links the 28 calibrated instance masks, paired section overlays, field-level annotations and participant scores. [MyoPath watershed settings](https://github.com/Hirriririir/MyoPath/blob/main/MyoPath2_segment.groovy) · [MyoQuant StarDist settings](https://github.com/lambda-science/MyoQuant/blob/main/src/myoquant/common_func.py)

The pilot was inconclusive. At 3 µm, tuned watershed led on mean held-out participant F1 (0.785 versus 0.760). Watershed led in P1 and P2, and StarDist led in C2 and C3. The prespecified rule required wins in three of four participants. P1 showed the largest difference, with 98 false positives and 29 misses for watershed versus 168 and 45 for StarDist. At a 2 µm tolerance, StarDist led by 0.005 mean F1. The blinded reference used an eight-native-pixel center grid, about 1.84 µm.

Run the coordinator in the fiber environment. Install the two detectors separately. The Linux archive used here has SHA-256 `19ec6d821678c99b943a61852d05c88a770b9fbc48bb09cd0209742a00015ee6`. Extract its `QuPath` directory under `.he-nuclei-tools/`, or set `he_nuclei.qupath` to the extracted launcher. The first StarDist invocation retrieves its pretrained weights. The freeze records the model, weights, script and plugin identities. [QuPath 0.6.0 Linux archive](https://github.com/qupath/qupath/releases/download/v0.6.0/QuPath-v0.6.0-Linux.tar.xz)

```bash
uv venv .venv-he-stardist --python /usr/bin/python3
uv pip install --python .venv-he-stardist/bin/python -r .devcontainer/he-nuclei-requirements.txt
python -m experiments.he_nuclei prepare
python -m experiments.he_nuclei tune
python -m experiments.he_nuclei infer
python -m experiments.he_nuclei evaluate
python -m experiments.he_nuclei verify
```

`prepare` verifies primary source, mask and sparse fiber labels, then selects eight 160 µm fields per section. The 12 µm guards are part of the anonymized PNGs. For a fresh reading, provide one JSON Lines record per blind PNG to `prepare --marks FILE`, including explicit empty readings. The mounted run supplies these records in `visual_annotations.jsonl`. Each record has `id`, `image_sha256`, `reader` (“AI visual annotation”), `empty` and `marks`. Each mark has native field-local `x` and `y`, a `status` of `D` (definite) or `U` (uncertain), and optional short-axis endpoints `axis_xy`. Supply only the anonymous RGB fields to the reader. The annotation lock binds every decision to the exact field and image checksum.

`tune` and `infer` accept `--method watershed` or `--method stardist`. Both methods must be frozen before whole-section inference. Development uses C1, P3 and P10. C2, C3, P1 and P2 supply the held-out comparison. Completed search trials and whole-section products can be resumed. Input hashes, the search grids, calibrated tile dimensions, participant split and runtime budgets are recorded in the root configuration or the resulting manifests.

Each section table contains every detected profile. Coordinates refer to pixel centers in the level-0 crop and the source slide. Instance labels are local to a detector and section. Scoring uses centers inside primary fibers larger than 200 µm² and centers within 3 µm outside those outlines. Overlapping exterior bands count once and have a blank fiber label. The reported endpoint is detection of individual nuclear profiles. Nuclear position classification requires separate validation.

## StarDist optimization on readable H&E tissue

Run `python -m experiments.stardist_optimization run` from the repository root in the fiber environment. The coordinator starts the pilot’s isolated StarDist interpreter for inference. The command resumes the experiment in `results/experiments/HE_StarDist_readable/`. The report is `evaluation/report.html`. Use `--config PATH` to select another configured destination.

The 225-setting development grid crosses three normalization methods, five working pixel sizes, five probability thresholds and three NMS thresholds. Each section supplies its own readable-tissue percentile estimates. Development fields use full inference tiles with the same halo, rescaling, network and instance stitching as the section export. Six axis-wise half steps refine the grid winner. The freeze ranks configurations by mean participant F1 at 3 µm, then by the number of false positives and inference time.

| Action after `python -m experiments.stardist_optimization` | Output or decision |
|---|---|
| `prepare` | Generate anonymous overviews and native patches in `defect_review/blind/`. Inspect sustained dark areas with the nuclear marks and detector outputs hidden. |
| `fields --defect-decisions FILE` | Freeze all 14 registered defect masks and overlays, then select 64 disjoint, stratified, guarded evaluation fields. The JSON file maps each anonymous section to its `overview_sha256`, `overview_note` and numbered `patches`. Each patch has its `sha256`, a `retain` or `exclude` decision and a reason. Optional `polygons` contain native section vertices in `xy` and a reason. |
| `fields --marks FILE` | Lock the fresh anonymous center annotations. Use the pilot's JSON Lines format and native field-local coordinates, including the guard. |
| `tune`, then `infer` | Search on C1, P3 and P10, freeze one detector and export all 14 native instance masks with per-label measurements and exclusions. |
| `rereads` | Generate anonymous native crops for every apparent FP and FN across scored arms and tolerances, mixed with matched nuclei and random eligible tissue centers. The target lies at the center of the image. Give the reader only `rereads/blind/`. |
| `rereads --reread-decisions FILE` | Freeze one visual call per crop. The JSON object maps each anonymous ID to its image `sha256`, a `call` of `nucleus`, `absent` or `unresolved`, and a reason. A nucleus also has its observed crop-local `center` in x, y order. |
| `evaluate`, then `verify` | Publish the comparison and independently replay scoring from the registered masks. |

The mounted experiment uses `defect_decisions.json`, `fresh_marks.jsonl` and `reread_decisions.json` in its output root. A new review can reuse these records when the image hashes match. The primary comparison uses the 64 fresh fields in C2, C3, P1 and P2. The [optimization report](data/ASCC3_patients/results/experiments/HE_StarDist_readable/evaluation/report.html) shows the original evaluation fields and the 2 and 4 µm sensitivities separately. Whole-section labels retain all detections. Eligibility and dark-defect exclusions are determined by the center, with scoring area measured on the native eligible pixel grid. The report links to every excluded mask label from both detectors, the classified discrepancies and the blinded reread decisions.

## H&E nuclear internalization

Run the following commands in the fiber environment. The mounted study includes the signed fiber review, frozen StarDist masks, native QC decisions and score-hidden position audit.

```bash
python -m atpase.he_nuclear_internalization run
python -m atpase.he_nuclear_internalization verify
```

The analysis starts with 80,929 primary H&E fibers larger than 200 µm². Each nuclear label is clipped to every fiber it overlaps on the registered native grid. A centroid-to-nucleus distance at most 75% of the centroid-to-boundary distance counts as internalized. Shared detections retain both fiber assignments. Position tables use crop-local level-0 pixel coordinates with the first pixel center at (0.5, 0.5). The section and participant tables give the numbers of positive, negative, indeterminate and excluded fibers and the separate nuclear-overlap denominator. The report opens with the reviewed sections and links to the masks, exclusion evidence, measurements and native audit examples. [Study report](data/ASCC3_patients/results/main/HE_StarDist_nuclear_internalization/publication/report.html) · [MyoQuant H&E implementation](https://github.com/lambda-science/MyoQuant/blob/main/src/myoquant/HE_analysis.py)

For a fresh build, set `paths.main.he_nuclear_internalization` to an empty destination in a copy of the study configuration. Pass `--config PATH` to each command. Run `prepare-review` to generate anonymous overviews and three-row fields showing raw H&E, fiber outlines and nuclear outlines. The mounted `qc_decisions.json` can be reused for identical review images. For new readings, key each record by anonymous section ID, bind its `files` to the image hashes in the review manifest, and record the reviewer, note, native-coordinate polygons and object decisions. Each polygon has `xy` vertices and a reason. Each object has a kind (`fiber` or `nucleus`), a native `xy` point inside the label and a reason. An empty list records an inspected section with no additional exclusions of that kind.

Run `freeze` to combine these readings with the prior verified defect and label decisions. Run `prepare-audit` to measure the sections and create the anonymous raw/overlay pairs under `audit/`. In `audit_decisions.json`, record the manifest binding, reviewer and a `calls` mapping from image ID to `internalized`, `peripheral`, `zero nuclei` or `unresolved`. The mounted readings can be reused when the image hashes match. Run `run` to publish the report, then `verify` to rebuild the defect masks, exclusion tables, fiber geometry, position measurements and summaries against the registered source data.

After testing 231 configurations, the search retained the original tile normalization, 0.22 µm/pixel scale, 0.45 probability threshold and 0.35 NMS threshold. On the fresh fields at 3 µm, mean participant F1 was 0.87557 on original tissue and 0.87576 for both runs on readable tissue. Masking removed one scored false positive in P2. Of 379 apparent false positives on fresh readable tissue, blinded AI rereading identified 125 spurious objects, 4 duplicates, 11 localization errors and 113 overlooked reference nuclei. The remaining 126 were unresolved.

## Archives and verification

The historical paired comparison is at `results/main/Cellpose_SAM/report.html`. The earlier watershed morphology, typing, color review and native cohort are under `results/main/Fast_Myo_*/`. Earlier posterior draws and reports are in `results/main/Fast_Myo_hierarchical_bayes*/`. The original C1 pilots and native search remain under `results/experiments/Fast_Myo_*/`.

```bash
python -m unittest discover -s tests -v
python -m tests.verify_study
```

The second command requires the mounted study. It verifies both SAM publications, the registered typing grid and measurements, the selected inventory, and the Bayesian report’s local links.
