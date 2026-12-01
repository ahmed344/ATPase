# ATPase
ATPase imaging

## Fast Myo fiber measurements

Run the analysis from the repository root in the project dev container.

```bash
python analyze_fast_myo.py data/ASCC3_patients/Processed data/ASCC3_patients/Fast_Myo_analysis --jobs 4
python -m unittest test_fast_myo
```

Open `report.html` in the output directory to inspect each section’s segmentation, magnified fields, size distributions and review notes. `fibers.csv` contains one row per measured profile. `sections.csv` gives counts, exclusion reasons, size statistics and within-section coefficients of variation. Each image has its own results, including images from the same slide.

The analysis uses level 2 of the calibrated RGB pyramid. Local bright ridges and stain transitions separate fiber interiors. Overlapping tiles supply boundary and seed estimates to a section-wide watershed. Weak interfaces between similarly stained regions are merged. Each accepted profile has a positive integer ID in `fibers.ome.tif` matching its CSV label. Centroids use level-0 pixels relative to the crop. Add the two coordinates from the crop filename to locate a centroid on the source slide.

Area is the number of labeled pixels times their calibrated area. Minimum Feret diameter is the smallest width of the profile’s convex hull, calculated after scaling X and Y in micrometers. The coefficient of variation is 100 × sample standard deviation / mean. Histograms use shared bins for each metric with a separate overflow bin.

`exclusions.ome.tif` stores candidate rejection reasons. Values 1–7 indicate contact with the crop edge, insufficient resolved area, elongation, disrupted outline, weak boundary evidence, heterogeneous staining, and faint background or debris, respectively. Values 8–11 record visually identified merges, folds or disrupted tissue, longitudinal profiles, and inclusion of non-muscle tissue. Zero indicates the absence of a rejected candidate at that pixel. Regions that did not generate a candidate have no positive label in either mask.

Visual review is particularly important for folded tissue, connective tissue, grouped small fibers and regions with faint boundaries. Four sampled fields per section are shown beside the outlines. Enter observations in the `status` and `review_notes` columns of `review.csv` and run the same command with `--report-only` to update the figures and tables. Use `flagged` for sections with unresolved errors. Review notes are tied to the section mask. The stain is recorded as Fast Myo throughout.

The eight largest automatic candidates in each image have a separate review panel and candidate CSV. The completed cohort analysis includes `adjudications.csv` with a decision for each candidate. Code 0 retains the profile and codes 8–11 exclude it. These identifiers refer to the automatic labels before review. The pipeline checks their original geometry, then regenerates the final mask IDs and measurements together. To reproduce the reviewed measurements in a new directory, pass `--adjudications data/ASCC3_patients/Fast_Myo_analysis/adjudications.csv` when running the analysis. Starting in an empty directory without that file produces the automatic measurements for review.
