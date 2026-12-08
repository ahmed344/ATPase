import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from atpase.config import settings
from atpase.he_cleanup import filter_section, rejection_reasons
from atpase.he_visual_review import record_sheet, small_review
from atpase.sam import geometry
from atpase.sam_analysis import matches_signature
from atpase.sam_publication import summaries
from atpase.sam_review import adjudicate


class MorphologyPublicationTests(unittest.TestCase):
    def test_blind_sheet_requires_one_decision_per_label_and_prevents_overwrite(self):
        labels = pd.DataFrame({"label": [11, 89], "image_sha256": "image", "mask_sha256": "mask"})
        with TemporaryDirectory() as temp, patch("atpase.he_visual_review.sheet_rows", return_value=(labels, "sheet")):
            root = Path(temp)
            for codes, reviewer in [("a", "reader"), ("ax", "reader"), ("an", " ")]:
                with self.assertRaises(ValueError):
                    record_sheet(root, 1, codes, reviewer)
            record_sheet(root, 1, "an", "reader")
            record_sheet(root, 1, "an", "reader")
            with self.assertRaises(AssertionError):
                record_sheet(root, 1, "na", "reader")
            signed = pd.read_csv(small_review(root)/"decisions/001/decisions.csv")
            pd.testing.assert_frame_equal(signed, labels.assign(visual_code=["a", "n"], reviewer="reader",
                                                               sheet_sha256="sheet"))

    def test_stronger_he_rule_uses_strict_native_area_and_inclusive_local_contrasts(self):
        cfg = settings("he_cleanup")
        # Each successive near miss violates exactly one small-profile criterion.
        columns = ["label", "area_um2", "r", "b", "ring_r", "ring_b"]
        features = pd.DataFrame([
            (7, 74.99, 150, 115, 168, 125),
            (9, 75.00, 150, 115, 168, 125),
            (17, 74.99, 151, 116, 169, 126),
            (23, 74.99, 150, 114, 168, 124),
            (38, 74.99, 150, 115, 167, 124),
            (49, 74.99, 150, 115, 168, 126),
        ], columns=columns).assign(g=50, ring_g=60)
        self.assertEqual(rejection_reasons(features, cfg).label.tolist(), [7])
        previous = {k: v for k, v in cfg.items() if not k.startswith("small_")}
        self.assertTrue(rejection_reasons(features, previous).empty)

    def test_he_cleanup_uses_local_stain_and_native_area_without_renumbering(self):
        labels = np.zeros((64, 120), np.uint32)
        rgb = np.full((32, 60, 3), [160, 62, 115], dtype=np.uint8)
        for i, label in enumerate((31, 72, 81, 102, 139)):
            x = i * 10 + 3
            labels[10:22, 2*x:2*(x+6)] = label
        rgb[5:11, 3:9] = [80, 16, 75]  # Dark and bluer than its immediate surroundings.
        rgb[1:16, 10:22] = [80, 16, 75]  # Same core color in uniformly dark tissue.
        rgb[1:16, 20:32] = [223, 215, 229]
        rgb[5:11, 23:29] = [185, 165, 190]  # Pale debris on glass.
        rgb[5:11, 33:39] = [80, 16, 75]  # Outside the native area screening range.
        rgb[5:11, 43:49] = [148, 45, 99]  # Small eosinophilic profile.
        labels[36, 81] = 149  # Falls between registered pyramid samples.
        previous = labels.copy()
        excluded = np.zeros_like(labels)
        excluded[60, 2] = 9
        reasons = pd.DataFrame({"label": [9], "reason": ["crop edge"]})
        table = pd.DataFrame({"label": [31, 72, 81, 102, 139, 149], "area_um2": [200, 36, 36, 201, 36, 36]})
        with patch("atpase.he_cleanup.read_level", return_value=(rgb, [1., 1.], [2, 2])):
            kept, rejected = filter_section("source", labels, excluded, table, reasons)
            again, same = filter_section("source", labels, excluded, kept, rejected)
        self.assertEqual(kept.label.tolist(), [72, 102, 139, 149])
        self.assertEqual(rejected.label.tolist(), [9, 31, 81])
        self.assertIn("nuclear", rejected.iloc[1].reason)
        self.assertIn("background", rejected.iloc[2].reason)
        np.testing.assert_array_equal(labels, np.where(np.isin(previous, [31, 81]), 0, previous))
        np.testing.assert_array_equal(excluded[previous > 0], np.where(labels == 0, previous, 0)[previous > 0])
        self.assertEqual(excluded[60, 2], 9)
        pd.testing.assert_frame_equal(again, kept)
        pd.testing.assert_frame_equal(same, rejected)

    def test_historical_checkpoint_requires_all_active_settings_and_input_identity(self):
        expected = {"eligibility": {"min_area_um2": 18}, "source_sha256": "source"}
        historic = {**expected, "eligibility": {"min_area_um2": 18, "texture_fraction": .025}}
        self.assertTrue(matches_signature(historic, expected, "eligibility"))
        for changed in ({"eligibility": {}}, {"eligibility": {"min_area_um2": 19}}, {"source_sha256": "other"}):
            self.assertFalse(matches_signature({**historic, **changed}, expected, "eligibility"))

    def test_exclusion_output_preserves_frozen_filter_and_sparse_ids(self):
        labels = np.zeros((50, 80), np.uint32)
        labels[10:20, 10:20] = 100
        labels[20:22, 6:8] = 15
        labels[:6, 42:48] = 22
        labels[20:22, 30:65] = 70
        rgb = np.zeros((*labels.shape, 3), np.uint8)
        previous = labels.copy()
        excluded = np.empty_like(labels)
        with patch.dict(settings("measurement"), exclude_tissue_edge=False, min_area_um2=18):
            expected = geometry(previous, (1, 1), rgb)
            table, reasons = geometry(labels, (1, 1), rgb, exclusions=excluded)
        pd.testing.assert_frame_equal(table, expected)
        np.testing.assert_array_equal(labels, previous)
        self.assertEqual(table.label.tolist(), [100])
        self.assertEqual(reasons.set_index("label").reason.to_dict(),
                         {15: "insufficient resolved area", 22: "crop edge", 70: "elongated"})
        self.assertEqual(set(np.unique(excluded)), {0, 15, 22, 70})
        self.assertFalse(np.any((labels > 0) & (excluded > 0)))

    def test_visual_decisions_bind_hash_and_geometry_and_keep_label_identity(self):
        mask = np.array([[0, 1, 1, 0, 5, 5], [0, 1, 1, 0, 5, 5]], dtype=np.uint32)
        table = geometry(mask, (1, 1))
        targets = table.assign(selection=["field_1 smallest_1", "largest_1"])
        signature = {"image_id": "crop", "stain": "H&E"}
        auto = {"signature": signature, "sha256": {"fibers.ome.tif": "hash"}}
        note = {**signature, "mask_sha256": "hash", "field_notes": ["Intact interior."],
                "largest_notes": "Single rim.", "smallest_notes": "Nuclear spot.",
                "reviewer": "test", "other_reviewed_decision": "keep", "exclude": {"1": "nuclear spot"}}
        meta = {"windows_xywh_level0": [[0, 0, 2, 2]]}
        decisions, kept = adjudicate(auto, note, targets, meta, table)
        self.assertEqual(kept.label.tolist(), [5])
        self.assertEqual(decisions.decision.tolist(), ["exclude", "keep"])
        self.assertEqual(table.label.tolist(), [1, 5])
        with self.assertRaises(ValueError):
            adjudicate(auto, {**note, "mask_sha256": "other"}, targets, meta, table)
        with self.assertRaises(AssertionError):
            adjudicate(auto, note, targets.assign(area_um2=1.), meta, table)

    def test_group_median_uses_equal_person_weight(self):
        frame = pd.DataFrame({"stain": "H&E", "group": "Patient", "specimen": ["A"]*8 + ["B"],
                              "image_id": ["a"]*7+["b","c"], "label": [*range(1,8),1,1],
                              "area_um2": [20]*8+[200], "min_feret_um": [4]*8+[16]})
        sections = frame[["stain","group","specimen","image_id"]].drop_duplicates()
        _, people, groups = summaries(frame, sections)
        self.assertEqual(people.n_sections.tolist(), [2,1])
        self.assertEqual(groups.median_person_area_um2.item(), 110)
        self.assertEqual(groups.median_person_min_feret_um.item(), 10)
