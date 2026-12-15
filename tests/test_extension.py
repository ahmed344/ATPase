"""Checks for the expanded cohort, including empty and weakly stained tissue."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from threadpoolctl import threadpool_limits

from atpase.expanded import LAYOUTS, owner_map, verify_scans
from atpase.section_overviews import FAST, color_map
from atpase.typing import CENTROIDS, classify, color_calls, log_blue_red
from hierarchical_bayes.cohort import DEFAULT, Analysis, validate_frames
from hierarchical_bayes.contrasts import section_comparisons
from hierarchical_bayes.expanded_outcomes import expanded_designs, full_counts
from hierarchical_bayes.model import prepare
from hierarchical_bayes.nuclear_inputs import NuclearData


class ExtendedStudy(unittest.TestCase):
    def test_scans_require_checksum_and_corresponding_name(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            repeat = root / "Ahmed HE et Fast Myosin ASSC3"
            repeat.mkdir()
            for stem in [*LAYOUTS, "P815021_HE_1"]:
                for dest in (root, repeat):
                    (dest / f"{stem}.ndpi").write_text(stem)
            for i in range(14):
                (root / f"{i}.ndpi").write_text(str(i))
            rows = verify_scans(root.rglob("*.ndpi"))
            self.assertEqual(sum(r["role"] == "new" for r in rows), 6)
            self.assertEqual(sum(r["role"] == "excluded HE_1" for r in rows), 1)
            (repeat / "P815021_HE_2.ndpi").write_text("different bytes")
            with self.assertRaisesRegex(ValueError, "Unmatched duplicate"):
                verify_scans(root.rglob("*.ndpi"))

    def test_split_merged_sections_with_one_owner_per_pixel(self):
        shapes = [[(0, 0), (7, 0), (7, 5), (0, 3)], [(0, 3), (7, 5), (7, 9), (0, 9)]]
        owners, boxes = owner_map(shapes, (8, 10))
        self.assertEqual([box[-1] for box in boxes], [1, 2])
        occupancy = np.zeros_like(owners)
        for y, x, w, h, i in boxes:
            occupancy[y : y + h, x : x + w] += owners[y : y + h, x : x + w] == i
        np.testing.assert_array_equal(occupancy, np.ones_like(owners))

    def test_brown_shift_and_brightness(self):
        # Scaling the offset channels leaves the log ratio unchanged.
        rgb = np.array([[159, 119, 79], [119, 99, 111]], dtype=np.uint8)
        brighter = (rgb.astype(float) + 1) * 1.5 - 1
        np.testing.assert_allclose(log_blue_red(rgb), log_blue_red(brighter))
        self.assertLess(log_blue_red(rgb)[0], log_blue_red(rgb)[1])
        y, x = np.indices((8, 8)).reshape(2, -1)
        xy = np.column_stack((x, y)) * 10.0
        light = (x + y) % 2
        score = -45.0 + light * 32 + (x - 4) * 0.3
        with threadpool_limits(1):
            for values in (score, score - 26, log_blue_red(rgb)[light]):
                result = classify(xy, values, np.ones(len(x)))
                np.testing.assert_array_equal(result.fiber_type, np.where(light, "type_1", "type_2"))

    def test_sparse_weak_and_empty_remain_unresolved_or_absent(self):
        with threadpool_limits(1):
            for n, reason in [(12, "sparse_neighbors"), (50, "weak_separation")]:
                values = np.full(n, -0.2)
                result = classify(np.column_stack((np.arange(n), np.zeros(n))), values, np.ones(n))
                self.assertTrue(result.unresolved_reason.eq(reason).all())
        rgb = np.full((32, 32, 3), 255, np.uint8)
        mask = np.zeros((32, 32), np.uint32)
        table = pd.DataFrame(columns=["label", *CENTROIDS])
        for ratio in (True, False):
            calls = color_calls(rgb, mask, table, (1.0, 1.0), (1, 1), log_ratio=ratio)
            self.assertTrue(calls.empty)
            np.testing.assert_array_equal(color_map(rgb, mask, calls, calls.fiber_type, FAST, True), rgb)

    def test_all_pairs_and_missing_tissue(self):
        ids = ["C4__9_0", "C4__5_1", "C4__6_1", "C4__2_4", "P1__5_1"]
        sections = pd.DataFrame(
            {
                "image_id": ids,
                "source_slide": [s.split("__")[0] for s in ids],
                "crop": [s.split("__")[1] + ".ome.tiff" for s in ids],
                "n_fibers": [1, 1, 1, 0, 1],
            }
        )
        specimens = {"C4": ["Control", "blue"], "P1": ["Patient", "red"]}
        raw = pd.DataFrame(
            {
                "image_id": [*ids[:3], ids[-1]],
                "label": 7,
                "area_um2": 30.0,
                "min_feret_um": 5.0,
                "fiber_type": "unresolved",
            }
        )
        f, c = validate_frames(raw, sections, specimens)
        cfg = yaml.safe_load(DEFAULT.read_text())
        a = Analysis(cfg, f, c, None, {"specimens": specimens}, {})
        d = prepare(f, "area_um2", "all", cfg["priors"])
        values = np.random.default_rng(42).normal(size=(4, 100, len(d.coefficient_names)))
        post = xr.Dataset(
            {"coefficient": (("chain", "draw", "term"), values)}, coords={"term": d.coefficient_names}
        )
        result = section_comparisons(a, post, "area_um2", "all", d)
        pairs = result[result.person == "C4"]
        self.assertEqual(len(pairs), 6)
        self.assertEqual(pairs.status.eq("Estimated").sum(), 3)
        self.assertEqual(pairs.status.eq("No eligible pair.").sum(), 3)
        self.assertFalse(pairs.duplicated(["section_a", "section_b"]).any())

    def test_outcome_specific_denominators_and_strict_ties(self):
        sections = pd.DataFrame({"section": ["s1", "s2", "s3"], "participant": "C4", "group": "Control"})
        f = pd.DataFrame(
            {
                "section": ["s1", "s1", "s2"],
                "minimum": [0.25, 0.75, np.nan],
                "reason": ["", "", "QC"],
                "scored": [1, 1, 0],
                "unresolved": [0, 0, 0],
                "radial_eligible": [True, True, False],
            }
        )
        data = NuclearData(f, sections, (0.75, 0.7, 0.8), (), None, {})
        models = expanded_designs(data, 0.25)
        self.assertEqual(len(models), 5)
        self.assertEqual(models[0].cells.positive.tolist(), [1])
        self.assertEqual(models[-1].cells.positive.tolist(), [0])
        self.assertEqual(models[-2].cells.n.tolist(), [2])
        self.assertEqual(full_counts(data, models[-1]).cells.n.tolist(), [2, 0, 0])
