import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import yaml

from atpase.storage import digest
from atpase.sam_inputs import typing_settings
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
        self.primary = self.results / study["paths"]["main"]["cellpose_analysis"]
        self.typing = self.results / study["paths"]["main"]["sam_typing"]
        self.primary.mkdir(parents=True)
        self.typing.mkdir()
        sections, fibers = [], []
        for person in study["specimens"]:
            slide = f"{person} Fast Myo"
            for xy in (["10_20", "20_30"] if person == "P10" else ["10_20"]):
                ident = f"{slide}__{xy}"
                sections.append(dict(image_id=ident, source_slide=slide, crop=xy + ".ome.tiff", n_fibers=3))
                for label, fiber_type in enumerate(TYPES, start=1):
                    fibers.append(dict(image_id=ident, label=label, area_um2=30 * label,
                                       min_feret_um=3 * label, fiber_type=fiber_type))
        sections = pd.DataFrame(sections)
        sections["specimen"] = sections.source_slide.str.split().str[0]
        sections["group"] = sections.specimen.map({p: v[0] for p,v in study["specimens"].items()})
        sections["stain"] = "Fast Myo"
        sections.to_csv(self.primary / "sections.csv", index=False)
        self.fibers = pd.DataFrame(fibers).merge(sections[["image_id","stain","group","specimen"]], on="image_id")
        self.fiber_path = self.typing / "typed_fibers.csv"
        self.fibers.drop(columns="fiber_type").to_csv(self.primary / "fibers.csv", index=False)
        proof = {f: digest(self.primary / f) for f in ("sections.csv", "fibers.csv")}
        self.record = {"settings": typing_settings(study), "primary_sha256": proof.copy(), "sections": {}}
        for ident in sections.image_id:
            hashes = {k: "example" for k in ("fibers.ome.tif", "measurements.csv", "section.json")}
            proof.update({f"images/Fast_Myo/{ident}/{k}": v for k,v in hashes.items()})
            self.record["sections"][ident] = {"sha256": hashes}
        (self.primary / "verification.json").write_text(json.dumps({"primary_sha256": proof}))
        study["sam_publication"]["reference_sections"]["Fast Myo"] = len(sections)
        study["sam_publication"]["reference_fibers"]["Fast Myo"] = len(self.fibers)
        (root / "study.yaml").write_text(yaml.safe_dump(study, sort_keys=False))
        self.save_calls()

    def save_calls(self):
        self.fibers["unresolved_reason"] = self.fibers.fiber_type.map(
            {"type_1": "", "type_2": "", "unresolved": "sparse_neighbors"})
        self.fibers.to_csv(self.fiber_path, index=False)
        self.record["typed_fibers_sha256"] = digest(self.fiber_path)
        (self.typing / "provenance.json").write_text(json.dumps(self.record))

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
        self.save_calls()
        self.read()
        self.cfg["participants"]["controls"].remove("C3")
        with self.assertRaisesRegex(ValueError, "typed requires at least two"):
            self.read()
        self.fibers.loc[self.fibers.image_id.str.startswith("C3 "), "area_um2"] = 0
        self.save_calls()
        with self.assertRaisesRegex(ValueError, "calibrated measurements"):
            self.read()


    def test_detect_changed_primary_table_or_typing_settings(self):
        self.record["settings"]["typing"]["radius_um"] = 123
        self.save_calls()
        with self.assertRaisesRegex(ValueError, "Typing settings"):
            self.read()
        with (self.primary / "fibers.csv").open("a") as out:
            out.write("\n")
        with self.assertRaisesRegex(ValueError, "Checksum differs"):
            self.read()

    def test_he_republication_preserves_draw_binding_only_for_identical_fast_myo(self):
        before = self.read().effective
        archive = self.primary.with_name("Cellpose_SAM_analysis_before_HE_cleanup")
        shutil.copytree(self.primary, archive)
        marker = self.primary / "verification.json"
        proof = json.loads(marker.read_text())
        path = self.primary / "fibers.csv"
        table = pd.read_csv(path)
        combined = pd.concat([table, table.iloc[:1].assign(stain="H&E")], ignore_index=True)
        combined.to_csv(path, index=False)
        proof["primary_sha256"][path.name] = digest(path)
        marker.write_text(json.dumps(proof))
        self.assertEqual(self.read().effective, before)
        combined.loc[0, "area_um2"] += 1
        combined.to_csv(path, index=False)
        proof["primary_sha256"][path.name] = digest(path)
        marker.write_text(json.dumps(proof))
        with self.assertRaisesRegex(ValueError, "different published Fast Myo"):
            self.read()
