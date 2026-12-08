import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from atpase.config import settings
from atpase.sam import geometry
from atpase.sam_analysis import matches_signature
from atpase.sam_publication import summaries
from atpase.sam_review import adjudicate


class MorphologyPublicationTests(unittest.TestCase):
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
