# ASCC3 muscle fiber morphology

Cellpose-SAM segments muscle fiber profiles in 13 Fast Myo and 14 H&E section crops. The primary publication contains calibrated automatic masks and measurements for both stains. The Bayesian comparison uses the Fast Myo profiles and their local stain classifications.

Run the commands below from the repository root in the project dev container or the project’s Python environment. Paths beginning with `results/` are relative to the mounted study at `data/ASCC3_patients/`.

## Commands

| Command | Result |
|---|---|
| `python cropping.py` | Optional. Crop whole sections from the NDPI scans in `Raw/` into a fresh `Processed_new/`. The published analysis uses the pyramids in `Processed/`. |
| `python analyze_cellpose_sam.py` | Apply each stain’s frozen SAM settings, then publish the masks, measurements, previews and summaries under `results/main/Cellpose_SAM_analysis/`. |
| `python analyze_cellpose_sam.py review` | Apply the signed visual decisions to a secondary copy under `reviewed/`. |
| `python analyze_cellpose_sam.py verify` | Check source and publication hashes, remeasure the native labels, and verify overlay registration, review decisions and report links. |
| `python type_fast_myo.py` | Classify all accepted primary Fast Myo labels and publish `typed_fibers.csv` and `provenance.json` in `results/main/Cellpose_SAM_fast_myo_typing/`. Use `--jobs N` to process sections concurrently. |
| `python -m hierarchical_bayes validate` | Verify typing coverage, calibrated measurements and section assignments across the full Fast Myo cohort, then print the selected participants and counts. |
| `python -m hierarchical_bayes run` | Fit or resume all four models and publish posterior draws, contrasts, diagnostic figures and the HTML report. |
| `python -m hierarchical_bayes plot` | Regenerate figures, contrasts and the report from the saved SAM draws. |

The root [study configuration](config.yaml) defines paths, stain-specific parameters, the specimen registry and CPU and memory budgets. Cropping, SAM morphology, typing and experiment commands accept `--config PATH`. The Bayesian commands accept their own [analysis configuration](hierarchical_bayes/config.yaml), which points to the study configuration. Choose a fresh destination for a changed segmentation run. CUDA and the frozen model environment are required for new inference.

## Masks, measurements and typing

The morphology report is `results/main/Cellpose_SAM_analysis/report.html`. In its `fibers.csv`, the identity of a profile is the combination of stain, image ID and native mask label. Label numbers can have gaps. Centroids use level-0 crop pixels. Area (µm²) and minimum Feret diameter (µm) use the calibrated native pixel footprint. The accepted and excluded OME-TIFF masks retain the original label values. The section’s `exclusions.csv` records the reason for each automatic exclusion.

The `infer`, `previews` and `publish` actions run individual morphology stages. Each section’s `panels/` contains the registered full preview, fields, size galleries and `review_targets.csv`. The decisions in `reviewed/inputs/` identify the inspected labels and bind them to the automatic mask and panel checksums.

For typing, the level-2 RGB stain and the native labels share the crop origin and integer pyramid stride. Within each label, the classifier takes the median of signed blue minus red after a 2 µm erosion, using the sampled profile if erosion removes its interior. Each fit uses up to 64 or 128 other fibers within 400 µm in the same tissue fragment. A two-population fit requires at least 32 neighbors, a BIC gain of 6, and separation of two shared standard deviations. A call requires probability of at least 0.90 with agreement in direction across supported scales. Under the study’s fast-myosin interpretation, locally light profiles are type 1 and locally dark profiles are type 2. Unresolved rows retain their native morphology and record the reason, including absence from the sampled grid.

The typing provenance records classifier settings, source and mask hashes, registration, and the published table hashes. The Bayesian reader checks the typing table against the primary morphology by image ID and label before selecting participants.

## Bayesian comparison

Open [the six-person SAM report](data/ASCC3_patients/results/main/Cellpose_SAM_Fast_Myo_hierarchical_bayes_subset_73bdeb48ea3a/report.html). P1, P2, P3 and P10 are the patients, and C1 and C2 are the controls. Together they contribute 90,331 fibers across 11 sections. The all-fiber fits include 5,016 unresolved calls. The resolved-type fits use 85,315 fibers.

Each metric has two lognormal models. Section effects are nested within people, who provide biological replication. Resolved-type fits estimate patient–control differences within each type and the group-by-type interaction. The report also gives type 1 versus type 2 contrasts and within-person section differences. Percent changes refer to model medians and are accompanied by 95% highest-density intervals.

Edit `participants` in the analysis configuration to select another roster. Full-cohort results use the configured output base. Each subset has a roster-specific suffix. Saved fits are bound to the input hashes, typing settings, participant assignments and model configuration. The report links to NetCDF draws, chain diagnostics and posterior predictive checks. For the published subset, each fit triggered a longer confirmation run for predictive tail discrepancies.

## Development fields and held-out evaluation

Run `python -m experiments.cellpose_sam search` to screen and refine SAM parameters separately on the C1 development fields for each stain. `evaluate` applies the resulting frozen settings to whole sections and scores the reserved and cohort audit fields. `run` performs both stages. Use `--stain 'Fast Myo'` or `--stain 'H&E'` to select one stain. To evaluate the published automatic masks using the original frozen settings, run the following command.

```bash
python -m experiments.cellpose_sam evaluate --published
```

New searches and evaluation tables are under `results/experiments/Cellpose_SAM_development/`. The locked raw-stain annotations and original stain-specific frozen settings are read from `results/experiments/Cellpose_SAM/`. The Fast Myo development landmarks come from `Fast_Myo_C1_pilot/review/`, with outlines and reserved fields in `Fast_Myo_native_search/` alongside that pilot.

## Archives and verification

The historical paired comparison is at `results/main/Cellpose_SAM/report.html`. The earlier watershed morphology, typing, color review and native cohort are under `results/main/Fast_Myo_*/`. Earlier posterior draws and reports are in `results/main/Fast_Myo_hierarchical_bayes*/`. The original C1 pilots and native search remain under `results/experiments/Fast_Myo_*/`.

```bash
python -m unittest discover -s tests -v
python -m tests.verify_study
```

The second command requires the mounted study. It verifies both SAM publications, the registered typing grid and measurements, the selected inventory, and the Bayesian report’s local links.
