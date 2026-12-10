# ATPase muscle biopsy project

The study aims to use ATPase staining to classify muscle fibers and relate fiber type to morphology when studying neuromuscular disorders in the ASCC3 cohort.

## Data

The dataset is mounted at `/workspaces/ATPase/data/ASCC3_patients`. Paths below are relative to that directory.

- `Raw/` contains seven NDPI scans in the folder ending in `Fast Myo` and seven in the folder ending in `HE` (H&E). The H&E folder also contains three TIFF files.
- `Processed/` contains 13 Fast Myo and 14 H&E pyramidal OME-TIFF section crops, grouped by stain folder and source slide. Use `Tissue-N_<x>_<y>.ome.tiff`, numbered per slide by level-0 crop origin in y then x order. Existing crops have relative links alongside the coordinate-only files used in signed publications.
- Keep original scans intact and derived images under a separate output directory. The repository excludes `data/` and `qp-projects/` from Git.

Record the stain as labeled. Confirm the assay and its interpretation from the staining records before assigning ATPase fiber types to Fast Myo images. For comparisons between stains, confirm the specimen and section correspondence before matching individual fibers.

## Current workflow

Start with the existing section crops for fiber analysis. To regenerate crops in a fresh directory, run the following from the repository root in the project dev container. Image-processing dependencies, including PyYAML, are listed in `.devcontainer/requirements.txt`.

```bash
python cropping.py data/ASCC3_patients/Raw data/ASCC3_patients/Processed_new
```

`cropping.py` selects detection settings from the source slide’s parent folder and processes NDPI files recursively. `atpase/crops.py` detects tissue sections and writes full-resolution crops with image pyramids. It copies physical pixel sizes into OME metadata when the source provides them. The objects produced by this step are whole tissue sections.

## Pipeline layout and configuration

- Use the repository’s `config.yaml` for study paths, calibrated parameters and runtime budgets. Document units and purpose there. Resolve paths through `atpase.config` and pass the active configuration to worker processes.
- Use Cellpose-SAM for fiber segmentation in both stains. Run `python analyze_cellpose_sam.py` for automatic masks, measurements and review panels. Use its `review` and `verify` actions for signed secondary decisions and publication checks. Keep shared processing in `atpase/`.
- Use the primary automatic masks in `results/main/Cellpose_SAM_analysis/` for statistical analysis. Preserve section identity, sparse labels, calibration and source hashes. Each mask label identifies one fiber within its section and stain.
- Show the reviewed H&E overviews first. Replay the 5,323 blinded small-profile decisions against the 93,322-profile archive with `python -m atpase.he_visual_review build` in a separate stage. Run the unit suite and `python -m tests.verify_study --staged-he` before promoting a staged update.
- Run `python type_fast_myo.py` to apply the local blue-minus-red classifier to the registered level-2 Fast Myo stain. Follow the documented fast-myosin interpretation of locally light type 1 and locally dark type 2. Preserve each unresolved row and its reason. Typing outputs belong in `results/main/Cellpose_SAM_fast_myo_typing/`.
- Run `python -m atpase.section_overviews` after typing and H&E position verification. The H&E maps use the strict central and internal cutoffs. The prevalence plots reconcile those counts to the saved posterior inputs.
- Run `python -m experiments.cellpose_sam search` and `evaluate` for SAM development and held-out evaluation. New experiments write to `results/experiments/Cellpose_SAM_development/`. Read the locked references and frozen parameters from the historical SAM experiment and C1 reference directories.
- Keep the paired comparison in `results/main/Cellpose_SAM/`, the earlier morphology and posterior draws in `results/main/Fast_Myo_*/`, and the original pilots, trials and reference marks in `results/experiments/{Cellpose_SAM,Fast_Myo_*}/`.
- Run `python -m unittest discover -s tests -v` from the repository root. With the published study mounted, `python -m tests.verify_study` checks the automatic and reviewed masks, calibration, sparse labels, hashes, typing coverage and selected cohort.

## Hierarchical Bayesian analysis

Use the verified primary SAM measurements for cross-sectional area (µm²) and minimum Feret diameter (µm). Validate all 110,870 Fast Myo fibers across 13 sections before applying the participant filter. P1, P2, P3 and P10 contribute 77,902 fibers, and controls C2 and C3 contribute 28,012. The all-fiber models use all 105,914 fibers across 11 sections, including 5,576 unresolved calls. People provide biological replication, with fibers nested in sections and sections nested in people. Use the 100,338 resolved fibers to estimate the within-type patient–control contrasts and the group-by-type interaction.

Use `hierarchical_bayes/config.yaml` for priors, sampling schedules, retries, diagnostic thresholds and the participant roster. The analysis reads study paths, specimen groups and colors, and CPU and memory budgets from the root configuration.

| Command from the repository root | Use |
|---|---|
| `python -m hierarchical_bayes validate` | Check full-cohort input integrity, then print the selected roster and counts. |
| `python -m hierarchical_bayes run` | Fit or resume compatible attempts and publish the draws, contrasts, figures and report. |
| `python -m hierarchical_bayes plot` | Regenerate the figures and report from saved draws. |

Open `results/main/Cellpose_SAM_Fast_Myo_hierarchical_bayes_subset_c2ff767025fd/report.html` under the mounted study. The earlier C1/C2 report and draws are in the sibling directory ending in `_subset_73bdeb48ea3a`. Inspect R-hat, effective sample sizes, divergences, traces and rank plots. Compare observed distributions and per-person quantiles with posterior replications, and record persistent discrepancies in the report.
