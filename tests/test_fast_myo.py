import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import tifffile

from atpase.analysis import (
    analyze_image, apply_visual_review, cohort_overview, metric_stats, summary_reports,
)
from atpase.measurement import measure, outer_layer, physical_geometry
from atpase.segmentation import merge_weak_interfaces, segment


class FastMyoTests(unittest.TestCase):
    def test_pixel_footprint_and_exclusions(self):
        labels = np.zeros((90, 90), np.int32)
        labels[10:20, 12:32] = 1
        labels[0:10, 52:62] = 2
        evidence = np.ones(labels.shape, np.uint8)
        accepted, rejected, table, reasons = measure(
            labels, evidence, evidence * 0, (0.5, 1.5), (4, 4), "test", exclude_tissue_edge=False)
        self.assertEqual(len(table), 1)
        row = table.iloc[0]
        self.assertAlmostEqual(row.area_um2, 150)
        self.assertAlmostEqual(row.min_feret_um, 10)
        self.assertEqual((row.centroid_x_level0_px, row.centroid_y_level0_px), (88, 60))
        self.assertEqual(accepted.max(), 1)
        self.assertEqual(rejected[5, 57], 1)
        self.assertEqual(reasons["crop edge"], 1)

    def test_rotated_rectangle(self):
        mask = np.zeros((120, 120), np.uint8)
        corners = cv2.boxPoints(((60, 60), (60, 24), 32)).round().astype(np.int32)
        cv2.fillConvexPoly(mask, corners, 1)
        feret, _, _ = physical_geometry(mask, 1, 1)
        self.assertLess(abs(feret - 24), 3)

    def test_fiber_crossing_tile_seam_and_background(self):
        rgb = np.full((330, 340, 3), 232, np.uint8)
        for center, color in [((128,128),(114,76,108)), ((178,128),(173,138,160)),
                              ((225,215),(95,57,79))]:
            cv2.ellipse(rgb, center, (22,16), 0, 0, 360, color, -1)
        for tile_size in (128, 512):
            labels, evidence, dark = segment(rgb, (1,1), tile_size)
            accepted, _, table, _ = measure(labels, evidence, dark, (1,1), (4,4), "test", rgb, exclude_tissue_edge=False)
            self.assertEqual(len(table), 3)
            self.assertEqual(len(np.unique(accepted[128,110:147])), 1)
            self.assertGreater(accepted[128,128], 0)
            for area in table.area_um2:
                self.assertLess(abs(area-np.pi*22*16), 0.12*np.pi*22*16)
        blank, _, _ = segment(rgb[:45,:45], (1,1))
        self.assertEqual(blank.max(), 0)

    def test_sample_cv(self):
        for values in ([], [20.0]):
            self.assertTrue(np.isnan(metric_stats(pd.Series(values, dtype=float))["cv_pct"]))
        self.assertAlmostEqual(metric_stats(pd.Series([10.,20.,30.]))["cv_pct"], 50)

    def test_blank_section_produces_empty_measurements_and_report(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"Fast Myo"/"Example slide"/"0_0.ome.tiff"
            path.parent.mkdir(parents=True)
            pixels = np.full((256,256,3),235,np.uint8)
            metadata = {"axes":"YXS","PhysicalSizeX":.25,"PhysicalSizeY":.25}
            with tifffile.TiffWriter(path,ome=True) as tif:
                tif.write(pixels,subifds=2,photometric="rgb",metadata=metadata)
                for step in (2,4):
                    tif.write(pixels[::step,::step],subfiletype=1,photometric="rgb")
            output = root/"analysis"
            analyze_image((path,output,None))
            summary_reports([path],output)
            row = pd.read_csv(output/"sections.csv").iloc[0]
            self.assertEqual(row.n_fibers,0)
            self.assertTrue(np.isnan(row.area_um2_cv_pct))
            self.assertTrue((output/"report.html").is_file())

    def test_short_contact_does_not_merge_neighboring_profiles(self):
        labels = np.zeros((90, 90), np.int32)
        labels[10:45, 10:40] = 1
        labels[10:45, 42:72] = 2
        labels[15:26, 40:42] = 1
        evidence = np.zeros(labels.shape,np.uint8)
        rgb = np.full((*labels.shape,3),100,np.uint8)
        joined = merge_weak_interfaces(labels,evidence,rgb)
        self.assertNotEqual(joined[20,20],joined[20,60])
        labels[10:45,40:42] = 1
        joined = merge_weak_interfaces(labels,evidence,rgb)
        self.assertEqual(joined[20,20],joined[20,60])

    def test_review_exclusion_updates_masks_and_measurements(self):
        labels = np.zeros((60,60),np.int32)
        labels[10:20,10:20] = 1
        labels[30:44,30:44] = 2
        evidence = np.ones(labels.shape,np.uint8)
        keep, excluded, fibers, counts = measure(labels,evidence,evidence*0,(1,1),(4,4),"test",exclude_tissue_edge=False)
        decisions = fibers.copy()
        decisions["exclusion_code"] = [8,0]
        keep, excluded, table = apply_visual_review(keep,excluded,fibers,fibers,decisions,counts)
        self.assertEqual(table.label.tolist(),[1])
        self.assertEqual(keep[33,33],1)
        self.assertEqual(keep[13,13],0)
        self.assertEqual(excluded[13,13],8)
        self.assertEqual(table.area_um2.iloc[0],196)
        decisions.loc[0,"centroid_x_level0_px"] += 1
        with self.assertRaises(ValueError):
            apply_visual_review(keep,excluded,fibers,fibers,decisions,counts)

    def test_outer_layer_and_enclosed_gap(self):
        labels = np.zeros((200, 200), np.int32)
        outside = set()
        for r in range(5):
            for c in range(5):
                if (r,c) == (2,2):  # enclosed empty space
                    continue
                label = 5*r+c+1
                y, x = 20+24*r, 20+24*c
                labels[y:y+20,x:x+20] = label
                if r in (0,4) or c in (0,4):
                    outside.add(label)
        labels[160:180,160:180] = 26  # detached fragment
        evidence = np.ones_like(labels, dtype=np.uint8)
        accepted, rejected, table, _ = measure(labels,evidence,evidence*0,(1,1),(4,4),"test")
        self.assertEqual(set(labels[rejected==12]), outside | {26})
        self.assertEqual(len(table), 8)
        self.assertTrue(np.all(accepted[labels==8]>0))

    def test_specimen_weighted_cohort(self):
        sections = pd.DataFrame({"image_id":["a","b","c"], "specimen":["C1","C1","C2"],
                                 "cohort":["Control"]*3, "n_fibers":[5,2,1],
                                 "n_admitted_by_dark_rule":[1,0,1], "excluded_outer_tissue_layer":[1,2,1]})
        fibers = pd.DataFrame({"image_id":["a"]*5+["b"]*2+["c"], "area_um2":[10]*7+[30],
                               "min_feret_um":[3]*7+[5]})
        with TemporaryDirectory() as tmp:
            cohort, _, pooled = cohort_overview(sections,fibers,Path(tmp))
        self.assertEqual(cohort["area_um2_median"],20)
        self.assertEqual(pooled["area_um2_median"],10)
        self.assertEqual(cohort["n_specimens"],2)

    def test_pale_internal_band_is_part_of_tissue(self):
        labels = np.zeros((200,300),np.int32)
        rgb = np.full((*labels.shape,3),235,np.uint8)
        rgb[20:180,20:280] = 180
        # A broad band of connective tissue separates two groups of fibers.
        n = 0
        for y in range(24,166,28):
            for x in (24,52,80,108,180,208,236,262):
                n += 1
                labels[y:y+18,x:x+16] = n
        plausible = np.ones(n+1,dtype=bool)
        plausible[0] = False
        exterior = set(outer_layer(labels,plausible,(1,1),rgb))
        self.assertIn(labels[82,25],exterior)
        self.assertNotIn(labels[82,109],exterior)
        self.assertNotIn(labels[82,181],exterior)

    def test_dark_rim_rescue_and_merged_interior(self):
        labels = np.zeros((80,190),np.int32)
        rgb = np.full((*labels.shape,3),97,np.uint8)
        for i in range(4):
            x = 10+i*44
            labels[15:53,x:x+32] = i+1
            rgb[15:53,x:x+32] = 115
        rgb[15:53,10:26] = 30
        rgb[15:53,26:42] = 70
        evidence = np.ones_like(labels,dtype=np.uint8)
        accepted, _, table, _ = measure(labels,evidence,evidence,(1,1),(4,4),"test",rgb,exclude_tissue_edge=False)
        self.assertTrue(table.loc[table.label==accepted[25,20],"admitted_by_dark_rule"].item())
        self.assertEqual(table.admitted_by_dark_rule.sum(),1)
        # A two-lobed candidate with sharply different interiors exceeds the retained variation limit.
        rgb[15:53,10:26] = 1
        rgb[15:53,26:42] = 108
        _, rejected, _, _ = measure(labels,evidence,evidence,(1,1),(4,4),"test",rgb,exclude_tissue_edge=False)
        self.assertEqual(rejected[25,20],6)


if __name__ == "__main__":
    unittest.main()
