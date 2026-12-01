import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import tifffile

from analyze_fast_myo import analyze_image, apply_visual_review, measure, merge_weak_interfaces, metric_stats, physical_geometry, segment, summary_reports


class FastMyoTests(unittest.TestCase):
    def test_pixel_footprint_and_exclusions(self):
        labels = np.zeros((90, 90), np.int32)
        labels[10:20, 12:32] = 1
        labels[0:10, 52:62] = 2
        evidence = np.ones(labels.shape, np.uint8)
        accepted, rejected, table, reasons = measure(
            labels, evidence, evidence * 0, (0.5, 1.5), (4, 4), "test")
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
            accepted, _, table, _ = measure(labels, evidence, dark, (1,1), (4,4), "test", rgb)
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
        keep, excluded, fibers, counts = measure(labels,evidence,evidence*0,(1,1),(4,4),"test")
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


if __name__ == "__main__":
    unittest.main()
