import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image, ImageColor

from atpase.crops import crop_tissues
from atpase.nuclear_display import position_classes, strict_counts
from atpase.section_overviews import FAST, color_map, draw_rays, export_pair, nucleus_edges
from atpase.tissues import image_id, slide_crops, tissue_names


class TissueOverviewTests(unittest.TestCase):
    def test_slide_names_aliases_and_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            slide = Path(tmp) / "C1"
            slide.mkdir()
            for name in ("40_0", "7_30", "60_30"):
                (slide / (name + ".ome.tiff")).touch()
            originals = slide_crops(slide, add_names=True)
            self.assertEqual(slide_crops(slide, add_names=True), originals)
            self.assertEqual(tissue_names([*map(image_id, originals), "P2__40_0"]),
                             {"C1__40_0": "Tissue-1", "C1__7_30": "Tissue-2",
                              "C1__60_30": "Tissue-3", "P2__40_0": "Tissue-1"})
            alias = slide / "Tissue-2_7_30.ome.tiff"
            self.assertEqual(alias.readlink(), Path("7_30.ome.tiff"))
            self.assertEqual(image_id(alias), image_id(alias.resolve()))
            alias.unlink()
            alias.touch()
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                slide_crops(slide)

    def test_new_crops_use_padded_numeric_origins(self):
        rgb = np.full((90, 180, 3), 255, np.uint8)
        rgb[50:70, 5:25] = rgb[8:28, 110:130] = (120, 10, 30)
        with tempfile.TemporaryDirectory() as tmp, patch("atpase.crops.openslide.OpenSlide") as opener, \
                patch("atpase.crops._read_rgb", return_value=rgb), patch("atpase.crops._write_crop") as write:
            slide = opener.return_value.__enter__.return_value
            slide.level_downsamples, slide.level_dimensions, slide.dimensions = [2], [(180, 90)], (360, 180)
            crop_tissues("C1.ndpi", level=0, results_dir=tmp, margin_ratio=.1)
            names = [args.args[5].name for args in write.call_args_list]
            self.assertEqual(names, ["Tissue-1_216_12.ome.tiff", "Tissue-2_6_96.ome.tiff"])

    def test_strict_classes_and_evaluable_denominators(self):
        fibers = pd.DataFrame(dict(section="one", minimum=[.24, .25, .74, .75, .75, np.nan, np.nan, .1],
                                   unresolved=[0, 0, 1, 0, 1, 0, 1, 0], reason=[""] * 7 + ["QC"]))
        classes = position_classes(fibers, fibers.minimum, .25, .75)
        self.assertEqual(classes.tolist(), ["central", "internal", "internal", "peripheral", "indeterminate",
                                            "zero", "indeterminate", "excluded"])
        self.assertEqual(strict_counts(fibers, .75).loc["one"].tolist(), [3, 5])
        self.assertEqual(strict_counts(fibers, .25).loc["one"].tolist(), [1, 4])

    def test_touching_sparse_labels_and_clipped_nucleus(self):
        mask = np.zeros((12, 14), dtype=np.int32)
        mask[1:11, 1:7], mask[1:11, 7:13] = 18, 4097
        fibers = pd.DataFrame(dict(label=[4097, 18], fiber_type=["type_2", "type_1"]))
        rgb = np.full((*mask.shape, 3), 220, np.uint8)
        outline = color_map(rgb, mask, fibers, fibers.fiber_type, FAST, False)
        fill = color_map(rgb, mask, fibers, fibers.fiber_type, FAST, True)
        for x, key in [(6, "type_1"), (7, "type_2")]:
            color = ImageColor.getrgb(FAST[key][1])
            np.testing.assert_array_equal(outline[4, x], color)
            np.testing.assert_array_equal(fill[5, x], color)
        np.testing.assert_array_equal(outline[4, 3], rgb[4, 3])
        np.testing.assert_array_equal(fill[4, 3], fill[4, 6])
        nucleus = np.zeros_like(mask)
        nucleus[3:9, 4:10] = 23
        pairs = pd.DataFrame({"fiber_label": [18], "nucleus_label": [23]})
        edges = nucleus_edges(mask, nucleus, pairs)
        self.assertTrue(edges[4, 6] and not edges[4, 7])
        pairs.loc[1] = [4097, 23]
        self.assertTrue(nucleus_edges(mask, nucleus, pairs)[4, 7])

    def test_ray_endpoints_in_both_exports(self):
        rgb = np.zeros((400, 2100, 3), np.uint8)
        fibers = pd.DataFrame(dict(label=[42], centroid_x_level0_px=[400.5], centroid_y_level0_px=[400.5]))
        pairs = pd.DataFrame(dict(fiber_label=[42, 42], nucleus_x_px=[800.5, 400.5], nucleus_y_px=[400.5, 600.5],
                                  boundary_x_px=[1200.5, 400.5], boundary_y_px=[400.5, 800.5]))
        view = draw_rays(rgb, fibers, pairs, (4, 4))
        with tempfile.TemporaryDirectory() as tmp:
            export_pair(Path(tmp), "Tissue-1_1_2", "rays", view, "C1 · Tissue-1", [])
            for path in Path(tmp).iterdir():
                with Image.open(path) as image:
                    scale = image.width / view.width
                    header = image.height - round(scale * view.height)
                    for x, y, yellow in [(150, 100, True), (250, 100, False), (100, 125, True), (100, 175, False)]:
                        r, g, b = image.getpixel((round(x * scale), header + round(y * scale)))
                        self.assertGreater(min(r, g), 130)
                        if yellow:
                            self.assertLess(b, 55)
                        else:
                            self.assertGreater(b, 130)
