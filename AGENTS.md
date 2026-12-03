# ATPase muscle biopsy project

The study aims to use ATPase staining to classify muscle fibers and relate fiber type to morphology when studying neuromuscular disorders in the ASCC3 cohort.

## Data

The dataset is mounted at `/workspaces/ATPase/data/ASCC3_patients`. Paths below are relative to that directory.

- `Raw/` contains seven NDPI scans in the folder ending in `Fast Myo` and seven in the folder ending in `HE` (H&E). The H&E folder also contains three TIFF files.
- `Processed/` contains 13 Fast Myo and 14 H&E pyramidal OME-TIFF section crops, grouped by stain folder and source slide. Each `<x>_<y>.ome.tiff` filename records the crop’s top-left position in level-0 pixels of its source slide.
- Keep original scans intact and derived images under a separate output directory. The repository excludes `data/` and `qp-projects/` from Git.

Record the stain as labeled. Confirm the assay and its interpretation from the staining records before assigning ATPase fiber types to Fast Myo images. For comparisons between stains, confirm the specimen and section correspondence before matching individual fibers.

## Current workflow

Start with the existing section crops for fiber analysis. To regenerate crops in a fresh directory, run the following from the repository root in the project dev container. Image-processing dependencies, including PyYAML, are listed in `.devcontainer/requirements.txt`.

```bash
python cropping.py data/ASCC3_patients/Raw data/ASCC3_patients/Processed_new
```

`cropping.py` selects detection settings from the source slide’s parent folder and processes NDPI files recursively. `atpase/crops.py` detects tissue sections and writes full-resolution crops with image pyramids. It copies physical pixel sizes into OME metadata when the source provides them. The objects produced by this step are whole tissue sections.

## Pipeline layout and configuration

- Use the repository's `config.yaml` for study paths and tunable scientific and runtime parameters. Include units and the purpose of new settings there. Resolve paths through `atpase.config` and pass the active configuration to worker processes and replay commands.
- Place shared segmentation, calibrated measurement, typing and review logic in `atpase/`. The main commands are `cropping.py`, `analyze_fast_myo.py`, `type_fast_myo.py`, `color_fast_myo.py` and `native_myo_cohort.py`. Put pilot runs and parameter searches in `experiments/` and invoke them with `python -m experiments.<module>`.
- Store cohort outputs, including earlier baselines and color review, under `results/main/` in the mounted study. Store C1 pilots, search checkpoints and reserved reference marks under `results/experiments/`. Use `python -m atpase.migrate_results` when upgrading an existing dataset. Preserve reviewed geometry, mask label identity, historical settings and source calibration.
- Put tests in `tests/` and run `python -m unittest discover -s tests -v` from the repository root. With the reviewed dataset mounted, `python -m tests.verify_study` also compares a fresh C1 replay to the saved pilot and verifies the published native cohort and its search references.
