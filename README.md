# ATPase
ATPase imaging

## Fast Myo fiber measurements

Run the analysis from the repository root in the project dev container.

```bash
python analyze_fast_myo.py data/ASCC3_patients/Processed data/ASCC3_patients/Fast_Myo_analysis_v2 --jobs 4
python -m unittest test_fast_myo
```

Open `report.html` in the output directory to inspect each section’s segmentation, magnified fields, size distributions and review notes. `fibers.csv` contains one row per measured profile. `sections.csv` gives counts, exclusion reasons, size statistics and within-section coefficients of variation. Each image has its own results, including images from the same slide.

The report links full-resolution section overlays, dark-candidate review panels, and separate vertical box plots for cross-sectional area and minimum Feret diameter. Each box represents one section. Controls C1–C3 use shades of blue. Patients P1, P2, P3 and P10 use shades of orange. In `specimens.csv`, each specimen’s statistics pool its section crops. Group medians and quartiles in `cohort.csv` use one median per specimen. The separately labeled pooled row summarizes all measured profiles.

The analysis uses level 2 of the calibrated RGB pyramid. Local bright ridges and stain transitions separate fiber interiors. Overlapping tiles supply boundary and seed estimates to a section-wide watershed. Weak interfaces between similarly stained regions are merged. Each accepted profile has a positive integer ID in `fibers.ome.tif` matching its CSV label. Centroids use level-0 pixels relative to the crop. Add the two coordinates from the crop filename to locate a centroid on the source slide.

Area is the number of labeled pixels times their calibrated area. Minimum Feret diameter is the smallest width of the profile’s convex hull, calculated after scaling X and Y in micrometers. The coefficient of variation is 100 × sample standard deviation / mean. Histograms use shared bins for each metric with a separate overflow bin.

`interior_green_median` records median smoothed green-channel intensity in the eroded fiber interior. The dark threshold is the section’s 25th percentile across non-border candidates of at least 18 µm². Only candidates in that range can use the relaxed rim test. It requires a median rim-to-center contrast of at least 42 and contrast greater than 8 on at least 88% of perimeter pixels. The original thresholds are 48 and 92%. Both require interior green standard deviation below 32. The `admitted_by_dark_rule` flag identifies measured profiles that needed the relaxation. Intensity is recorded in scanner units for Fast Myo.

The tissue-edge detector combines the stained section footprint with plausible fiber candidates. It estimates glass brightness at the image border and traces each fragment’s external contour after closing narrow gaps. Each point on the perimeter is assigned to the nearest plausible profile in that fragment. This removes one layer, irrespective of individual fiber width. Enclosed gaps and vessels do not create an exterior boundary.

`exclusions.ome.tif` stores candidate rejection reasons. Values 1–7 indicate contact with the crop edge, insufficient resolved area, elongation, disrupted outline, weak boundary evidence, heterogeneous staining, and faint background or debris, respectively. Values 8–11 record visually identified merges, folds or disrupted tissue, longitudinal profiles, and inclusion of non-muscle tissue. Code 12 marks otherwise eligible profiles on the outer tissue layer. Code 13 records incomplete or mistraced outlines identified during review. Zero indicates the absence of a rejected candidate at that pixel. Regions that did not generate a candidate have no positive label in either mask.

Visual review is particularly important for folded tissue, connective tissue, grouped small fibers and regions with faint boundaries. Four sampled fields per section are shown beside the outlines. Enter observations in the `status` and `review_notes` columns of `review.csv` and run the same command with `--report-only` to update the figures and tables. Use `flagged` for sections with unresolved errors. Review notes are tied to the section mask. The stain is recorded as Fast Myo throughout.

The eight largest automatic candidates in each image have a separate review panel and candidate CSV. The completed v2 `adjudications.csv` includes those candidates, every additional interior candidate admitted by the dark rule, and applicable earlier exclusions matched by geometry. Code 0 retains the profile and codes 8–11 or 13 exclude it. These identifiers refer to automatic labels before review. The pipeline checks their original geometry, then regenerates the final mask IDs and measurements together. To reproduce the reviewed measurements in a fresh directory, pass `--adjudications data/ASCC3_patients/Fast_Myo_analysis_v2/adjudications.csv`. Starting in an empty directory without decisions produces automatic measurements for review. The original run is in `data/ASCC3_patients/Fast_Myo_analysis/`.
