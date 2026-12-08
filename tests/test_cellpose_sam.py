import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import tifffile

from atpase.config import settings
from atpase.images import save_mask, spec
from atpase.measurement import outer_layer, physical_geometry
from atpase.sam import geometry, predict, seam_pairs, tiled, verify_mask
from experiments.cellpose_scoring import evaluate_field, rates


class SamTests(unittest.TestCase):
    def test_native_geometry_calibration_and_label_identity(self):
        labels = np.zeros((21, 35), np.uint32)
        labels[3:7, 5:14] = 900
        labels[10:17, 14:20] = 12
        scales = [0.5, 2.0]
        table = geometry(labels, scales)
        row = table.set_index("label").loc[900]
        self.assertEqual(row.area_um2, 36)
        self.assertEqual(row.min_feret_um, 4.5)
        self.assertEqual(row.centroid_x_level0_px, 9.5)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "raw.ome.tif"
            mask = Path(temp) / "labels.ome.tif"
            tifffile.imwrite(
                path,
                np.zeros((*labels.shape, 3), np.uint8),
                photometric="rgb",
                metadata={
                    "axes": "YXS",
                    "PhysicalSizeX": 500,
                    "PhysicalSizeXUnit": "nm",
                    "PhysicalSizeY": 0.002,
                    "PhysicalSizeYUnit": "mm",
                },
            )
            self.assertEqual(spec(path), (labels.shape, scales))
            save_mask(mask, labels, scales)
            np.testing.assert_array_equal(verify_mask(mask, path, table), labels)
            with self.assertRaises(AssertionError):
                verify_mask(mask, path, table.assign(label=table.label[::-1].to_numpy()))
            save_mask(mask, labels, scales[::-1])
            with self.assertRaisesRegex(ValueError, "geometry"):
                verify_mask(mask, path, table)

    def test_tile_corner_and_parallel_reconciliation(self):
        rgb = np.full((85, 103, 3), 240, np.uint8)
        for pt, r in [((30, 30), 12), ((62, 54), 13), ((84, 15), 7)]:
            cv2.circle(rgb, pt, r, (20, 20, 20), -1)

        def segment(patch):
            return cv2.connectedComponents((patch[:, :, 0] < 100).astype(np.uint8))[1]

        with (
            patch.dict(settings("cellpose_sam"), core_um=30),
            patch.dict(settings("cellpose_sam"), halo_um=16),
        ):
            a = tiled(rgb, (1, 1), segment)
            b = tiled(rgb, (1, 1), segment, workers=3)
        np.testing.assert_array_equal(a, b)
        expected = segment(rgb)
        np.testing.assert_array_equal(a > 0, expected > 0)
        ids = [np.unique(a[expected == k]).tolist() for k in (1, 2, 3)]
        self.assertTrue(all(len(item) == 1 for item in ids))
        self.assertEqual(len({item[0] for item in ids}), 3)
        # A merged prediction on one side cannot unite two old labels on the same interface.
        self.assertEqual(len(seam_pairs(np.array([1, 1, 2, 2]), np.array([3, 3, 3, 3]), 0.4)), 1)

    def test_rgb_resampling_and_final_area_cutoff(self):
        class FakeModel:
            def eval(self, rgb, **kwargs):
                self.rgb = rgb
                self.options = kwargs
                mask = np.zeros(rgb.shape[:2], np.uint16)
                mask[3:6, 2:4] = 42
                mask[1, 8] = 7
                return mask, None, None

        model = FakeModel()
        rgb = np.zeros((17, 41, 3), np.uint8)
        mask = predict(rgb, (0.5, 1), {"pitch_um": 2, "flow": 0.4, "cellprob": -1}, model)
        self.assertEqual(model.rgb.shape, (8, 10, 3))
        self.assertEqual(model.options["cellprob_threshold"], -1)
        self.assertEqual(mask.shape, rgb.shape[:2])
        with patch.dict(settings("measurement"), exclude_tissue_edge=False, min_area_um2=18):
            t = geometry(mask, (0.5, 1), rgb)
        self.assertEqual(t.label.tolist(), [42])
        self.assertEqual(t.area_um2.iat[0], np.sum(mask == 42) * 0.5)

    def test_strict_matching_extra_split_merge_and_morphology(self):
        mask = np.zeros((40, 60), np.uint32)
        mask[6:12, 6:12] = 5
        mask[7:12, 14:18] = 8
        mask[7:12, 18:22] = 9
        mask[8:14, 27:37] = 17
        mask[20:24, 32:36] = 22
        mask[26:29, 20:24] = 55
        g = geometry(mask, (0.5, 2))
        marks = [
            ["ambiguous", [8, 8]],
            ["ambiguous", [15, 8], [20, 9]],
            ["ambiguous", [28, 10]],
            ["ambiguous", [34, 10]],
            ["ambiguous", [40, 15]],
        ]
        field = {
            "field": "A",
            "stain": "H&E",
            "specimen": "C1",
            "image_id": "C1",
            "role": "audit",
            "origin": [100, 200],
            "scoring_box": [0, 0, 50, 35],
            "marks": marks,
            "uncertain": [[21, 27]],
            "polygons": [
                {"field": "A", "mark": 1, "xy_native": [[106, 206], [111, 206], [111, 211], [106, 211]]}
            ],
        }
        t, out, detail = evaluate_field(field, mask, g, (0.5, 2), [100, 200], "test")
        for key, value in {
            "reference_fibers": 5,
            "single": 1,
            "split": 1,
            "merged_profiles": 2,
            "merged_objects": 1,
            "missed": 1,
            "extra": 1,
            "fp": 4,
            "fn": 4,
        }.items():
            self.assertEqual(t[key], value, key)
        self.assertAlmostEqual(rates(pd.DataFrame([t]))["f1"], 0.2)
        self.assertEqual((detail[0]["x"], detail[0]["y"]), (108, 208))
        self.assertEqual(
            (out[0]["iou"], out[0]["area_error_um2"], out[0]["feret_error_um"]), (1.0, 0.0, 0.0)
        )

    def test_rotated_rectangle(self):
        mask = np.zeros((120, 120), np.uint8)
        corners = cv2.boxPoints(((60, 60), (60, 24), 32)).round().astype(np.int32)
        cv2.fillConvexPoly(mask, corners, 1)
        feret, _, _ = physical_geometry(mask, 1, 1)
        self.assertLess(abs(feret - 24), 3)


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
