import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import yaml

from hierarchical_bayes.cohort import DEFAULT, FITS, TYPES, read_analysis
from hierarchical_bayes.fitting import bind_run
from hierarchical_bayes.model import prepare


class ParticipantSelectionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.cfg = yaml.safe_load(DEFAULT.read_text())
        study = yaml.safe_load((DEFAULT.parent / self.cfg["study_config"]).read_text())
        study["paths"]["study"] = "."
        roster = {"controls": ["C1", "C2", "C3"], "patients": ["P1", "P2", "P3", "P10"]}
        study["specimens"] = {person: ["Control", "blue"] for person in roster["controls"]}
        study["specimens"].update({person: ["Patient", "orange"] for person in roster["patients"]})
        (root / "study.yaml").write_text(yaml.safe_dump(study, sort_keys=False))
        self.cfg.update(study_config="study.yaml", participants=roster)
        self.config_path = root / "analysis.yaml"
        self.results = root / study["paths"]["results"]
        self.native = self.results / study["paths"]["main"]["native"]
        self.native.mkdir(parents=True)

        sections, fibers = [], []
        for person in study["specimens"]:
            slide = f"{person} Fast Myo"
            for xy in (["10_20", "20_30"] if person == "P10" else ["10_20"]):
                ident = f"{slide}__{xy}"
                sections.append(dict(image_id=ident, source_slide=slide, crop=xy + ".ome.tiff", n_fibers=3))
                for label, fiber_type in enumerate(TYPES, start=1):
                    fibers.append(dict(image_id=ident, label=label, area_um2=30 * label,
                                       min_feret_um=3 * label, fiber_type=fiber_type))
        pd.DataFrame(sections).to_csv(self.native / "sections.csv", index=False)
        self.fibers = pd.DataFrame(fibers)
        self.fiber_path = self.native / "typed_fibers.csv"
        self.fibers.to_csv(self.fiber_path, index=False)
        (self.native / "completed.json").write_text(json.dumps({"sections": len(sections), "accepted": len(fibers)}))

    def read(self):
        self.config_path.write_text(yaml.safe_dump(self.cfg))
        return read_analysis(self.config_path)

    def test_subset_drives_all_models_and_report_inputs(self):
        full = self.read()
        self.assertEqual(full.people_per_group.to_dict(), {"Control": 3, "Patient": 4})
        self.cfg["participants"]["patients"].remove("P10")
        subset = self.read()
        people = {"C1", "C2", "C3", "P1", "P2", "P3"}
        self.assertEqual(subset.people_per_group.to_dict(), {"Control": 3, "Patient": 3})
        self.assertEqual(set(subset.effective["specimens"]), people)
        self.assertEqual(set(subset.superplot_colors), people)
        for field in ("fibers", "coverage"):
            original = getattr(full, field)
            expected = original.loc[original.person != "P10"].reset_index(drop=True)
            pd.testing.assert_frame_equal(getattr(subset, field), expected)
        for metric, mode in FITS:
            design = prepare(subset.fibers, metric, mode, subset.config["priors"])
            self.assertEqual(set(design.cells.person), people)
            self.assertEqual(design.cells.n.sum(), 18 if mode == "all" else 12)

    def test_full_and_subset_run_compatibility(self):
        roster = self.cfg.pop("participants")
        legacy = self.read()
        self.assertEqual(legacy.output, self.results / self.cfg["output"])
        legacy.output.mkdir(parents=True)
        bind_run(legacy, create=True)
        self.cfg["participants"] = roster
        bind_run(self.read(), create=False)

        roster["patients"].remove("P10")
        subset = self.read()
        self.assertEqual(subset.output.parent, legacy.output.parent)
        self.assertNotEqual(subset.output, legacy.output)
        subset.output.mkdir()
        bind_run(subset, create=True)
        roster["patients"].reverse()
        roster["controls"].reverse()
        reordered = self.read()
        self.assertEqual(reordered.output, subset.output)
        bind_run(reordered, create=False)
        roster["patients"].remove("P3")
        roster["patients"].append("P10")
        self.assertNotIn(self.read().output, (subset.output, legacy.output))
        roster["patients"].append("P3")
        restored = self.read()
        self.assertEqual(restored.output, legacy.output)
        bind_run(restored, create=False)

    def test_invalid_participant_lists(self):
        controls = ["C1", "C2", "C3"]
        cases = [
            (None, "patients and controls"),
            ({"patients": ["P1", "P2"]}, "patients and controls"),
            ({"patients": "P1", "controls": controls}, "list of specimen IDs"),
            ({"patients": ["P1", "P20"], "controls": controls}, "Unknown participant: P20"),
            ({"patients": ["P1", "P1"], "controls": controls}, "Duplicate participant: P1"),
            ({"patients": ["P1", "P2"], "controls": ["C1", "P1"]}, "Duplicate participant: P1"),
            ({"patients": ["P1", "C2"], "controls": ["C1", "C3"]}, "C2 is assigned to Control"),
            ({"patients": ["P1"], "controls": controls}, "all requires at least two"),
            ({"patients": ["P1", "P2"], "controls": []}, "all requires at least two"),
        ]
        for roster, error in cases:
            with self.subTest(roster=roster), self.assertRaisesRegex(ValueError, error):
                self.cfg["participants"] = roster
                self.read()

    def test_full_input_integrity_and_selected_type_replication(self):
        # Only C1 and C3 contribute type 2 to the full control group.
        mask = self.fibers.image_id.str.startswith("C2 ") & (self.fibers.fiber_type == "type_2")
        self.fibers.loc[mask, "fiber_type"] = "unresolved"
        self.fibers.to_csv(self.fiber_path, index=False)
        self.read()
        self.cfg["participants"]["controls"].remove("C3")
        with self.assertRaisesRegex(ValueError, "typed requires at least two"):
            self.read()
        self.fibers.loc[self.fibers.image_id.str.startswith("C3 "), "area_um2"] = 0
        self.fibers.to_csv(self.fiber_path, index=False)
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            self.read()
