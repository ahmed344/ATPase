"""Integration checks for configuration, process boundaries and the pre-YAML study layout."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import tifffile
import yaml

from atpase.config import DEFAULT_CONFIG, activate, bind_run, config, load_config, pool_config, settings
from atpase.migrate_results import migrate
from atpase.native import Settings
from cropping import process_slides
from native_myo_cohort import verify_links


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(activate, config())
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.cfg = load_config()
        self.cfg.filename = self.base / "alternate.yaml"
        self.cfg.values["paths"]["study"] = "study with spaces"
        self.cfg.values["paths"]["results"] = "outputs"
        self.root = self.cfg.path("study")
        self.root.mkdir()
        activate(self.cfg)

    def test_analysis_and_typing_commands_with_changed_config_and_explicit_paths(self):
        self.cfg.values["segmentation"]["level"] = 0
        self.cfg.values["runtime"]["jobs"] = 2
        self.cfg.values["typing"].update(neighbors=[8, 24], radius_um=117, min_neighbors=8)
        self.cfg.filename.write_text(yaml.safe_dump(self.cfg.values))
        input_dir = self.base / "explicit crop root"
        crop = input_dir / "Fast Myo" / "C1 example" / "0_0.ome.tiff"
        crop.parent.mkdir(parents=True)
        tifffile.imwrite(crop, np.full((120, 120, 3), 235, np.uint8), ome=True, photometric="rgb",
                         metadata={"axes": "YXS", "PhysicalSizeX": 1, "PhysicalSizeY": 1})
        tools = DEFAULT_CONFIG.parent
        for script, arguments in [("analyze_fast_myo.py", [input_dir]),
                                  ("type_fast_myo.py", ["--processed", input_dir, "--jobs", "1"])]:
            subprocess.run([sys.executable, tools / script, "--config", self.cfg.filename, *arguments],
                           cwd=self.base, check=True, capture_output=True, text=True)
        output = self.cfg.path("typing")
        report = (output / "report.html").read_text()
        self.assertIn("117 µm", report)
        self.assertIn("8 and 24", report)
        self.assertIn("n_neighbors_8", pd.read_csv(output / "typed_fibers.csv").columns)
        verify_links(output / "report.html")

    def test_spawned_worker_receives_the_effective_snapshot(self):
        self.cfg.values["measurement"]["min_area_um2"] = 53
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                 **pool_config()) as pool:
            self.assertEqual(pool.submit(settings, "measurement").result()["min_area_um2"], 53)

    def test_cached_search_uses_scientific_settings_and_archived_keys(self):
        run = self.cfg.path("search")
        bind_run(run, "search")
        self.cfg.values["runtime"]["native_workers"] += 1
        self.cfg.values["paths"]["main"]["native"] = "main/new-cohort"
        bind_run(run, "search")
        self.cfg.values["native"]["hue_threshold"] = 7
        with self.assertRaisesRegex(ValueError, "Settings or inputs changed"):
            bind_run(run, "search")
        short_key = "4.5_29_0.66_0.74_0.65_18"
        self.assertEqual(Settings.from_key(short_key).key(), short_key)
        self.assertEqual(Settings.from_key(short_key).hue_threshold, 5)
        self.assertEqual(Settings().hue_threshold, 7)

    def test_stain_specific_crop_configuration_reaches_slide_writer(self):
        raw = self.cfg.path("raw")
        slide = raw / "scanner HE" / "slide.ndpi"
        slide.parent.mkdir(parents=True)
        slide.touch()
        self.cfg.values["cropping"]["stains"]["he"]["closing_ratio"] = 0.031
        with patch("cropping.crop_tissues", return_value=[None]) as write:
            process_slides(raw, self.cfg.path("crop_output"))
        self.assertEqual(write.call_args.kwargs["min_hole_ratio"], 0.031)
        self.assertEqual(write.call_args.kwargs["hsv_lower"], (0, 95, 0))

    def test_migration_preflights_every_destination_and_resumes(self):
        legacy_search = self.root / "Fast_Myo_native_search"
        trial = "4.5_29_0.66_0.74_0.65_18"
        (legacy_search / "baseline/guided").mkdir(parents=True)
        (legacy_search / "selection.json").write_text(json.dumps({
            "selected": trial, "source": str(legacy_search / "baseline/guided")}))
        (legacy_search / "report.html").write_text("<p>Frozen study</p>")
        (legacy_search / "good_candidates.csv").write_text(f"trial,reproduce\n{trial},old command\n")
        legacy_native = self.root / "Fast_Myo_native"
        legacy_native.mkdir()
        (legacy_native / "report.html").write_text('<a href="../Fast_Myo_native_search/report.html">C1</a>')
        backup = self.root / "Fast_Myo_color_previous_20261202"
        backup.mkdir()
        (backup / "decisions.csv").write_bytes(b"untouched")
        native = self.cfg.path("native")
        native.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            migrate(self.root)
        self.assertTrue(legacy_search.is_dir())
        self.assertTrue(backup.is_dir())
        native.rmdir()
        # Simulate interruption after the first directory was renamed.
        search = self.cfg.path("search")
        search.parent.mkdir(parents=True)
        legacy_search.rename(search)
        migrate(self.root)
        saved = json.loads((search / "selection.json").read_text())
        self.assertEqual(saved, {"selected": trial, "source": "baseline/guided"})
        self.assertTrue((search / saved["source"]).is_dir())
        verify_links(native / "report.html")
        commands = pd.read_csv(search / "good_candidates.csv")
        self.assertIn("-m experiments.search_native_fast_myo", commands.reproduce[0])
        self.assertEqual((native.parent / backup.name / "decisions.csv").read_bytes(), b"untouched")
        mtime = (search / "selection.json").stat().st_mtime_ns
        migrate(self.root)
        self.assertEqual((search / "selection.json").stat().st_mtime_ns, mtime)
