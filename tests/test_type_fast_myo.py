import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits
import tifffile

from atpase.measurement import FIBER_COLUMNS
from atpase.analysis import image_id, mask_digest
from atpase.figures import ATLAS, COLORS, EXCLUDED, section_overviews, type_codes, type_outlines
from atpase.typing import (LocalFit, classify, fit_neighborhood, fragment_ids,
                           resolve_fits, run, summarize, verify_mask)


class FastMyoTypingTests(unittest.TestCase):
    def test_gradient_and_opposite_calls_at_identical_intensity(self):
        y, x = np.indices((12, 61)).reshape(2, -1)
        light = (x+y) % 2 == 1
        intensity = 45.0 + x + 24*light
        xy = np.column_stack((x, y)) * 15
        with threadpool_limits(limits=1):
            output = classify(xy, intensity, np.ones(len(x)))
        np.testing.assert_array_equal(output.fiber_type, np.where(light, "type_1", "type_2"))
        target_light = (x == 12) & (y == 1)
        target_dark = (x == 36) & (y == 0)
        self.assertEqual(intensity[target_light].item(), intensity[target_dark].item())
        self.assertLess(output.loc[target_light, "local_threshold_green"].item(),
                        output.loc[target_dark, "local_threshold_green"].item())

    def test_unequal_proportions_and_probability_boundary(self):
        values = np.r_[np.linspace(20, 32, 12), np.linspace(58, 70, 52)]
        with threadpool_limits(limits=1):
            dark = fit_neighborhood(values, 26)
            light = fit_neighborhood(values, 64)
            boundary = fit_neighborhood(values, dark.threshold)
        self.assertTrue(dark.supported)
        self.assertLess(dark.p_light, .1)
        self.assertGreater(light.p_light, .9)
        self.assertAlmostEqual(boundary.p_light, .5)
        self.assertLess(dark.threshold, (26+64)/2)
        self.assertEqual(resolve_fits({64: boundary})[:2], ("unresolved", "borderline_intensity"))

    def test_sparse_fragments_radius_and_excluded_self(self):
        xy = np.column_stack([np.arange(76), np.zeros(76)])
        xy[-1, 0] = 900
        fragments = np.r_[np.ones(32), np.full(44, 2)]
        intensity = np.full(76, 80.)
        intensity[-2] = np.nan
        output = classify(xy, intensity, fragments)
        self.assertEqual(output.loc[0, "n_neighbors_64"], 31)
        self.assertEqual(output.loc[0, "unresolved_reason"], "sparse_neighbors")
        self.assertEqual(output.loc[32, "n_neighbors_64"], 41)
        self.assertEqual(output.loc[32, "unresolved_reason"], "weak_separation")
        self.assertEqual(output.iloc[-2].unresolved_reason, "missing_intensity")
        self.assertEqual(output.iloc[-1].n_neighbors_128, 0)

    def test_conflicting_scales_or_single_supported_scale(self):
        dark = LocalFit(64, 15, 3, 80., .07)
        light = LocalFit(128, 8, 2.2, 60., .72)
        weak = LocalFit(128, 5, 2.2, 60., .98)
        self.assertEqual(resolve_fits({64: dark, 128: light}), ("unresolved", "scale_disagreement", None))
        self.assertEqual(resolve_fits({64: dark, 128: weak}), ("type_2", "", 64))
        self.assertEqual(resolve_fits({64: weak, 128: dark}), ("type_2", "", 128))

    def test_fragments_separated_by_glass_and_anisotropic_area(self):
        mask = np.zeros((120, 200), np.uint32)
        mask[35:45, 28:38] = 1
        mask[75:85, 68:78] = 2
        mask[35:45, 165:175] = 3
        rgb = np.full((*mask.shape, 3), 235, np.uint8)
        rgb[20:100, 20:90] = 110
        rgb[20:60, 150:190] = 80
        table = pd.DataFrame({"label": [3, 2, 1], "area_um2": [150.]*3})
        scales = (1, 1.5)
        ids = fragment_ids(mask, rgb, scales, table.label.to_numpy(), np.array([[170,40],[73,80],[33,40]]))
        self.assertTrue((ids > 0).all())
        self.assertEqual(ids[1], ids[2])
        self.assertNotEqual(ids[0], ids[1])
        verify_mask(mask, table, 3, scales)
        table.loc[0, "area_um2"] = 100
        with self.assertRaisesRegex(ValueError, "areas"):
            verify_mask(mask, table, 3, scales)

    def test_summary_statistics_and_empty_type(self):
        section = dict(image_id="image", source_slide="slide", crop="crop", status="flagged", review_notes="")
        table = pd.DataFrame({"fiber_type": ["type_1", "type_1", "unresolved"],
                              "area_um2": [10., 20., 1000.], "min_feret_um": [2., 4., 50.]})
        rows = summarize(table, section)
        self.assertEqual([r["n"] for r in rows], [2, 0, 1])
        self.assertAlmostEqual(rows[0]["percent_of_accepted"], 200/3)
        self.assertAlmostEqual(rows[0]["area_um2_sd"], np.sqrt(50))
        self.assertEqual(rows[0]["min_feret_um_median"], 3)
        self.assertTrue(np.isnan(rows[1]["area_um2_mean"]))
        self.assertTrue(np.isnan(rows[2]["area_um2_sd"]))

    def test_full_overview_preserves_stain_and_label_boundaries_at_strip_seam(self):
        rgb = np.full((450, 820, 3), (83, 62, 70), np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint32)
        mask[370:405, 20:65] = 1
        mask[370:405, 65:110] = 2
        mask[384:410, 140:180] = 3
        mask[360:385, 205:250] = 4
        rejected = np.zeros_like(mask, dtype=np.uint8)
        rejected[384:410, 275:310] = 12
        table = pd.DataFrame({"label": [3, 1, 4, 2], "fiber_type": ["type_2", "type_1", "unresolved", "type_1"]})
        codes = type_codes(table)
        overlay = type_outlines(rgb, mask, codes, rejected)
        for x, color in [(20, COLORS["type_1"]), (64, COLORS["type_1"]), (65, COLORS["type_1"]),
                         (150, COLORS["type_2"]), (215, COLORS["unresolved"]), (290, EXCLUDED),
                         (40, rgb[384,40]), (320, rgb[384,320])]:
            np.testing.assert_array_equal(overlay[384,x], color)
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            section_overviews(rgb, mask, rejected, codes, [], 0, "C1 example__0_0", dest)
            with Image.open(dest/"overview_full.jpg") as full:
                self.assertEqual(full.size, (820, 512))
                strip = np.asarray(full.crop((0, 62+382, 320, 62+387))).astype(float)
                np.testing.assert_allclose(strip, overlay[382:387,:320], rtol=0, atol=20)

    def test_command_on_blank_reviewed_crop_and_stale_mask(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "Processed"
            path = processed / "Fast Myo" / "C1 slide" / "0_0.ome.tiff"
            path.parent.mkdir(parents=True)
            rgb = np.full((120,120,3), 230, np.uint8)
            tifffile.imwrite(path, rgb, ome=True, photometric="rgb",
                             metadata={"axes":"YXS", "PhysicalSizeX":1, "PhysicalSizeY":1})
            ident = image_id(path)
            analysis = root / "segmentation"
            dest = analysis / "images" / ident
            dest.mkdir(parents=True)
            for name in ("fibers", "exclusions"):
                tifffile.imwrite(dest / (name + ".ome.tif"), np.zeros(rgb.shape[:2], np.uint8))
            info = dict(image_id=ident, stain="Fast Myo", shape_yx=[120,120], level=0, downsample_xy=[1,1],
                        pixel_size_xy_um=[1,1], review_windows_xy_size=[[20,20,50]])
            (dest/"section.json").write_text(json.dumps(info))
            pd.DataFrame(columns=FIBER_COLUMNS).to_csv(dest/"measurements.csv", index=False)
            manifest = pd.DataFrame([dict(image_id=ident, source_slide="C1 slide", crop=path.name, n_fibers=0,
                                          status="flagged", review_notes="Blank field", mask_digest=mask_digest(dest, info))])
            manifest.to_csv(analysis/"sections.csv", index=False)
            out = root / "typing"
            run(analysis, processed, out)
            summary = pd.read_csv(out/"image_type_summary.csv")
            self.assertEqual(summary.n.tolist(), [0, 0, 0])
            self.assertTrue(summary.percent_of_accepted.isna().all())
            self.assertTrue(pd.read_csv(out/"typed_fibers.csv").empty)
            self.assertIn("Blank field", (out/"report.html").read_text())
            tables = [(out/f).read_bytes() for f in ("typed_fibers.csv", "image_type_summary.csv")]
            run(analysis, processed, out, figures_only=True)
            self.assertEqual(tables, [(out/f).read_bytes() for f in ("typed_fibers.csv", "image_type_summary.csv")])
            self.assertTrue((out/ATLAS).is_file())
            self.assertTrue((out/"images"/ident/"overview_full.jpg").is_file())
            manifest["mask_digest"] = "stale"
            manifest.to_csv(analysis/"sections.csv", index=False)
            with self.assertRaisesRegex(ValueError, "digest"):
                run(analysis, processed, out)


if __name__ == "__main__":
    unittest.main()
