"""Replay the reviewed C1 crop and check the published study against its own manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import tifffile

from atpase.analysis import fast_myo_images, image_id, mask_digest
from atpase.color_review import GEOMETRY
from atpase.config import config, parse_args, pilot_crop, replay_command, study_path
from atpase.native import Settings
from native_myo_cohort import verify_links, verify_section_files


def verify_replay():
    pilot = study_path("pilot")
    with TemporaryDirectory(prefix="c1-verification-", dir=pilot.parent) as temp:
        replay = Path(temp)
        subprocess.run([sys.executable, "-m", "experiments.pilot_fast_myo", str(pilot_crop()),
                        str(replay), "--config", str(config().filename)], check=True)
        for name in ("fibers.ome.tif", "exclusions.ome.tif"):
            with tifffile.TiffFile(pilot / name) as old, tifffile.TiffFile(replay / name) as new:
                np.testing.assert_array_equal(old.asarray(), new.asarray())
                before, after = [ET.fromstring(t.ome_metadata).find(".//{*}Pixels") for t in (old, new)]
                for axis in ("X", "Y"):
                    for key in (f"PhysicalSize{axis}", f"PhysicalSize{axis}Unit"):
                        if before.attrib[key] != after.attrib[key]:
                            raise ValueError(f"{name}: calibration differs in {key}")
        for saved in pilot.glob("*.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(saved), pd.read_csv(replay / saved.name),
                                          check_exact=True)
        verify_links(replay / "report.html")
        print(f"C1 replay matched both calibrated masks and all {len(list(pilot.glob('*.csv')))} CSVs.")


def verify_review_geometry(candidates, decisions, keys):
    expected = pd.read_csv(candidates).set_index(keys).sort_index()
    if expected.empty and not decisions.is_file():
        return
    actual = pd.read_csv(decisions).set_index(keys).sort_index()
    if not expected.index.is_unique or not actual.index.is_unique:
        raise ValueError(f"Duplicate candidate or review key in {candidates} or {decisions}")
    pd.testing.assert_index_equal(expected.index, actual.index)
    np.testing.assert_allclose(expected[GEOMETRY], actual[GEOMETRY], rtol=0, atol=1e-6)


def verify_study():
    for page in study_path("results").rglob("*.html"):
        verify_links(page)
    color_review = study_path("color_review")
    verify_review_geometry(color_review/"proposals/review_candidates.csv", color_review/"decisions.csv",
                           ["image_id", "label"])
    highres = study_path("highres")/"review"
    for folder, decision in (("combined", highres/"decisions.csv"), ("guided", highres/"guided/decisions.csv")):
        verify_review_geometry(highres/folder/"to_review.csv", decision, ["label"])
    native_reviews = (study_path("native")/"work").glob("*/review/pending.csv")
    for pending in native_reviews:
        verify_review_geometry(pending, pending.parent/"decisions.csv", ["image_id", "label"])
    search = study_path("search")
    source = search / json.loads((search / "selection.json").read_text())["source"]
    for file in ("fibers.ome.tif", "exclusions.ome.tif", "measurements.csv", "adjudications.csv"):
        if not (source / file).is_file():
            raise FileNotFoundError(source / file)
    reserved = search / "reserved"
    locked = json.loads((reserved / "locked.json").read_text())["sha256"]
    locked["wider_reference.json"] = json.loads((reserved / "wider_locked.json").read_text())["sha256"]
    for name, digest in locked.items():
        if hashlib.sha256((reserved / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen review file differs: {name}")
    for name in ("good_candidates.csv", "candidate_shortlist.csv"):
        for row in pd.read_csv(search / name).itertuples():
            if row.reproduce != replay_command() + row.trial or Settings.from_key(row.trial).key() != row.trial:
                raise ValueError(f"Invalid replay for {row.trial}")
            if not (search / row.directory / "result.json").is_file():
                raise FileNotFoundError(row.directory)
    crops = {image_id(p) for p in fast_myo_images(study_path("processed"))}
    for key in ("analysis", "color", "native"):
        run = study_path(key)
        sections = pd.read_csv(run / "sections.csv")
        if set(sections.image_id) != crops:
            raise ValueError(f"{key}: section manifest differs from crop identifiers")
        for row in sections.itertuples():
            folder = run / "images" / row.image_id
            info = json.loads((folder / "section.json").read_text())
            if mask_digest(folder, info) != row.mask_digest:
                raise ValueError(f"{key}: mask digest differs for {row.image_id}")
    native = study_path("native")
    sections = pd.read_csv(native / "sections.csv").set_index("image_id")
    fibers = pd.read_csv(native / "typed_fibers.csv")
    if fibers.duplicated(["image_id", "label"]).any():
        raise ValueError("Duplicate native fiber identifiers")
    counts = fibers.groupby("image_id").size().reindex(sections.index, fill_value=0)
    np.testing.assert_array_equal(sections.n_fibers, counts)
    for ident, group in fibers.groupby("image_id"):
        verify_section_files(native / "images" / ident, group)
    completed = json.loads((native / "completed.json").read_text())
    if (len(sections), len(fibers)) != (completed["sections"], completed["accepted"]):
        raise ValueError("Native cohort totals differ from the frozen completion record")
    print(f"Verified cohort reports and saved masks: {len(sections)} sections, {len(fibers):,} native profiles.")


if __name__ == "__main__":
    parse_args(argparse.ArgumentParser(description=__doc__))
    verify_replay()
    verify_study()
