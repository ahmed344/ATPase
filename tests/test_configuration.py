"""Integration checks for configuration, process boundaries and stain-specific cropping."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from atpase.config import activate, config, load_config, pool_config, settings
from cropping import process_slides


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

    def test_spawned_worker_receives_the_effective_snapshot(self):
        self.cfg.values["measurement"]["min_area_um2"] = 53
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                 **pool_config()) as pool:
            self.assertEqual(pool.submit(settings, "measurement").result()["min_area_um2"], 53)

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
