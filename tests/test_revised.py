"""Regression tests for the statistical exclusion and archived metadata."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import yaml

from atpase import revised
from atpase.config import DEFAULT_CONFIG, load_config
from atpase.revised_report import stain_tables
from atpase.storage import digest
from hierarchical_bayes.cohort import selected_specimens


class RevisedStudy(unittest.TestCase):
    def test_metadata_change_is_exact_and_repeatable(self):
        raw = (b"id,Cond,Notes\r\nC1 P745852,Control,Unchanged\r\n"
               b"C4 P727061,Control,First sentence. Second sentence.\r\nC5 P815021,Control,\r\n")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "samples.csv"
            snapshot = Path(temp) / "archive/samples.csv"
            path.write_bytes(raw)
            sha = digest(path)
            for _ in range(2):
                revised.update_metadata(path, snapshot, sha)
                self.assertEqual(snapshot.read_bytes(), raw)
                self.assertEqual(snapshot.with_suffix(".sha256").read_text(), f"{sha}  samples.csv\n")
                self.assertEqual(path.read_bytes(), raw.replace(
                    b"Second sentence.", b"Second sentence. Excluded from statistical analysis due to insufficient biopsy quality."
                ))
            path.write_bytes(raw + b"unrelated edit\n")
            with self.assertRaisesRegex(ValueError, "Checksum differs"):
                revised.update_metadata(path, snapshot, sha)
            self.assertEqual(path.read_bytes(), raw + b"unrelated edit\n")
            snapshot.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "Checksum differs"):
                revised.update_metadata(path, snapshot, sha)

    def test_missing_or_duplicate_biopsy_rejected(self):
        header = b"id,Cond,Notes\n"
        row = b"C4 P727061,Control,Existing.\n"
        for raw in (header, header + row * 2, header + row.replace(b"Control", b"Patient")):
            with self.assertRaises(ValueError):
                revised.revised_metadata(raw)

    def test_quoted_notes_and_no_final_newline(self):
        raw = b'id,Cond,Notes\nC4 P727061,Control,"First, second."'
        self.assertEqual(revised.revised_metadata(raw), raw[:-1] + b" " + revised.NOTE.encode() + b'"')

    def test_configs_borrow_all_sources_and_filter_both_models(self):
        with TemporaryDirectory() as temp:
            archive, output = Path(temp) / "old", Path(temp) / "new"
            archive.mkdir()
            study = load_config(DEFAULT_CONFIG).values
            study["paths"]["results"] = str(archive)
            study["specimens"].update({p: ["Control", "blue"] for p in ("C4", "C5", "C6")})
            for name in ("config.yaml", "ratio.yaml"):
                (archive / name).write_text(yaml.safe_dump(study))
            original = {"participants": {"patients": ["P1", "P2", "P3", "P10"],
                                         "controls": ["C2", "C3", "C4", "C5", "C6"]}}
            for name in ("bayes.yaml", "sensitivity.yaml"):
                (archive / name).write_text(yaml.safe_dump(original))
            with patch.object(revised, "ARCHIVE", archive), patch.object(revised, "RUN", output):
                configs = dict(revised.configurations())
            for name in ("config.yaml", "ratio.yaml"):
                cfg = configs[name]
                self.assertEqual(cfg["paths"]["results"], str(output))
                self.assertEqual(cfg["specimens"], study["specimens"])
                for key in ("cellpose_analysis", "he_nuclear_internalization", "sam_typing", "age_matched"):
                    self.assertEqual(Path(cfg["paths"]["main"][key]), load_config(archive / name).path(key))
            for name in ("bayes.yaml", "sensitivity.yaml"):
                roster = selected_specimens(configs[name], study["specimens"])
                self.assertEqual(set(roster), {"C2", "C3", "C5", "C6", "P1", "P2", "P3", "P10"})
                self.assertEqual(yaml.safe_load((archive / name).read_text()), original)

    def test_reversals_exclude_transitions_to_or_from_unresolved(self):
        frame = pd.DataFrame(dict(person=["C5"] * 4, image_id=["a", "a", "b", "b"],
                                  primary=["type_1", "type_1", "type_2", "unresolved"],
                                  ratio=["type_2", "unresolved", "type_2", "type_1"]))
        sections, people = stain_tables(frame)
        self.assertEqual(sections.reversed.tolist(), [1, 0])
        self.assertEqual(people.loc[0, ["profiles", "both_resolved", "changed", "reversed"]].tolist(),
                         [4, 2, 3, 1])
