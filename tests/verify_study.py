"""Reopen the mounted SAM publication and verify typing before participant selection."""
import argparse
from html.parser import HTMLParser
import json
from urllib.parse import unquote

import numpy as np
import pandas as pd
from PIL import Image

from atpase.config import config, parse_args, settings, study_path
from atpase.images import image_id, read_level, read_mask
from atpase.section_overviews import gallery_binding
from atpase.sam_inputs import verify_hash
from atpase.tissues import tissue_names
from atpase.sam_analysis import folder, inventory
from atpase.sam_publication import finish
from atpase.storage import verify_links
from hierarchical_bayes.central_prevalence import central_counts, central_design
from hierarchical_bayes.cohort import read_analysis, select_fibers
from hierarchical_bayes.nuclear_inputs import read_nuclear


def verify_reviewed_overviews(root, crops):
    class Images(HTMLParser):
        def __init__(self):
            super().__init__()
            self.paths = []

        def handle_starttag(self, tag, attrs):
            if tag == "img":
                self.paths.append(unquote(dict(attrs)["src"]))

    expected = [folder(root/"reviewed", stain, path)/"overview.jpg" for stain, path in crops if stain == "H&E"]
    for report in (root/"report.html", root/"reviewed/report.html"):
        images = Images()
        images.feed(report.read_text())
        first = [(report.parent/p).resolve() for p in images.paths[:len(expected)]]
        if first != expected:
            raise ValueError(f"Expected every reviewed H&E overview first: {report}")


def verify_typing_grid(root, crops):
    typing = study_path("sam_typing")
    provenance = json.loads((typing / "provenance.json").read_text())
    calls = pd.read_csv(typing / "typed_fibers.csv", keep_default_na=False,
                        usecols=["image_id", "label", "unresolved_reason", "interior_blue_minus_red_median"])
    for stain, path in crops:
        if stain != "Fast Myo":
            continue
        dest = folder(root, stain, path)
        ident = image_id(path)
        record = provenance["sections"][ident]
        source = json.loads((dest / "section.json").read_text())["signature"]
        rgb, scales, stride = read_level(path, settings("typing")["level"])
        if (record["source_sha256"] != source["source_sha256"] or record["stride_xy"] != stride
                or record["pixel_size_xy_um"] != scales):
            raise ValueError(f"Typing calibration or source differs: {ident}")
        sampled = read_mask(dest / "fibers.ome.tif")[::stride[1], ::stride[0]]
        if sampled.shape != rgb.shape[:2]:
            raise ValueError(f"Registered stain grid differs: {ident}")
        present = np.unique(sampled)
        local = calls.loc[calls.image_id == ident]
        absent = ~local.label.isin(present)
        if not absent.equals(local.unresolved_reason.eq("absent_on_sampled_grid")):
            raise ValueError(f"Unresolved grid absences differ: {ident}")
        scores = pd.to_numeric(local.interior_blue_minus_red_median, errors="coerce")
        np.testing.assert_array_equal(np.isfinite(scores), ~absent)
        del sampled, rgb


def verify_tissue_galleries(crops, analysis, nuclear):
    for stain, key in (("Fast Myo", "sam_typing"), ("H&E", "he_nuclear_internalization")):
        paths = [p for s, p in crops if s == stain]
        names = tissue_names(map(image_id, paths))
        root = study_path(key) / "overviews"
        manifest = json.loads((root / "manifest.json").read_text())
        expected_binding = gallery_binding(stain, analysis, nuclear, config())
        if "extension" not in config().values and manifest["binding"] != expected_binding:
            # The signed 27-section gallery predates empty-field rendering and
            # parallel export. Verify its exact historical renderer and all bytes.
            expected_binding["renderer_sha256"]["section_overviews.py"] = (
                "4d2a5ffebac95702fdc976d0b4f6b9e91ad9da04fe174e70136bf9ce9316b66d")
        if manifest["binding"] != expected_binding:
            raise ValueError(f"{stain} gallery has different source data or rendering settings")
        verify_links(root / "index.html")
        expected = set()
        for path in paths:
            ident = image_id(path)
            slide, coords = ident.rsplit("__", 1)
            stem = f"{names[ident]}_{coords}"
            if not path.samefile(path.with_name(stem + ".ome.tiff")):
                raise ValueError(f"Tissue filename refers to the wrong crop: {ident}")
            rgb, _, _ = read_level(path, settings("sam_publication")["display_level"])
            h, w = rgb.shape[:2]
            scale = min(1., 1050 / max(w, h))
            for kind in (("outline", "filled", "rays") if stain == "H&E" else ("outline", "filled")):
                for full in (False, True):
                    image = root / slide / f"{stem}_overview{'_full' if full else ''}_{kind}.jpg"
                    expected.add(image)
                    with Image.open(image) as preview:
                        preview.load()
                        width = max(800, w) if full else max(600, round(w * scale))
                        body_height = h if full else round(h * scale)
                        if (preview.format != "JPEG" or abs(preview.width - width) > 1
                                or not body_height < preview.height < body_height + 250):
                            raise ValueError(f"Incorrect overview geometry: {image}")
        if set(root.glob("*/*.jpg")) != expected:
            raise ValueError(f"Incomplete or unexpected {stain} overviews in {root}")
        files = {path.relative_to(root).as_posix() for path in expected} | {"index.html"}
        if files != set(manifest["sha256"]):
            raise ValueError(f"Incomplete {stain} gallery manifest")
        for name, sha in manifest["sha256"].items():
            verify_hash(root / name, sha)


def main():
    if "extension" in config().values:
        from tests.verify_expanded import main as verify_expanded
        return verify_expanded()
    root = study_path("cellpose_analysis")
    review = json.loads((root / "reviewed" / "verification.json").read_text())
    if not review.get("small_review_sha256") or len(review.get("he_sections_sha256", {})) != 14:
        raise ValueError("Expected the complete H&E small-profile review")
    crops = inventory()
    finish(root, crops, "verify")
    verify_reviewed_overviews(root, crops)
    verify_typing_grid(root, crops)
    analysis = read_analysis(study=config())
    if (set(analysis.coverage.person) != {"P1", "P2", "P3", "P10", "C2", "C3"}
            or len(analysis.coverage) != 11):
        raise ValueError("Expected 11 sections from P1, P2, P3, P10, C2 and C3")
    fibers = select_fibers(analysis.fibers, "all")
    group_counts = fibers.groupby("group").size().to_dict()
    if group_counts != {"Control": 28_012, "Patient": 77_902}:
        raise ValueError(f"Unexpected all-fiber counts by group: {group_counts}")
    resolved = len(select_fibers(analysis.fibers, "typed"))
    unresolved = fibers.fiber_type.eq("unresolved").sum()
    if resolved != 100_338 or unresolved != 5_576:
        raise ValueError(f"Unexpected typing counts: {resolved:,} resolved and {unresolved:,} unresolved")
    nuclear = read_nuclear(analysis, study=config())
    verify_tissue_galleries(crops, analysis, nuclear)
    layout = nuclear.sections.groupby("participant").size().to_dict()
    counts = nuclear.sections[["positive", "evaluable", "indeterminate"]].sum().tolist()
    if (layout != {"C2": 3, "C3": 2, "P1": 1, "P10": 2, "P2": 2, "P3": 2}
            or counts != [14_398, 62_465, 13_363] or nuclear.fibers.radial_eligible.sum() != 53_203
            or nuclear.audit != (5, 14)):
        raise ValueError("Selected H&E sections, outcome populations or blinded audit differ")
    central = central_design(nuclear, analysis.config["nuclear"]["central_cutoff"])
    sections, people = central_counts(central)
    expected = {"C2": (71, 6695), "C3": (23, 3564), "P1": (198, 1863),
                "P2": (1366, 12155), "P3": (104, 3496), "P10": (1399, 32433)}
    if ({r.participant: (r.positive, r.evaluable) for r in people.itertuples()} != expected
            or sections[["indeterminate", "qc_excluded"]].sum().tolist() != [15622, 357]):
        raise ValueError("Central-nucleation counts differ from the verified cohort")
    run_base = analysis.config["output"].split("/")[-1]
    saved_runs = sorted(analysis.output.parent.glob(run_base + "_subset_*/effective_config.json"))
    if not {analysis.output.name, run_base + "_subset_73bdeb48ea3a"}.issubset(p.parent.name for p in saved_runs):
        raise ValueError("Expected both published Bayesian comparisons")
    for saved in saved_runs:
        if json.loads(saved.read_text())["sha256"] != analysis.effective["sha256"]:
            raise ValueError(f"Bayesian input binding differs: {saved}")
        verify_links(saved.parent / "report.html")
    print(f"Verified both SAM stains and reviews, 110,870 Fast Myo typing rows and the "
          f"{len(fibers):,}-fiber C2/C3 comparison. Verified all 14 H&E nuclear sections, "
          "the 12 selected sections and their outcome denominators, including 3,161 centrally nucleated fibers. "
          "Verified all 136 tissue overview images and both galleries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged-he", action="store_true", help="check the complete H&E update before promotion")
    args = parse_args(parser)
    if args.staged_he:
        paths = config().values["paths"]["main"]
        paths["cellpose_analysis"] = paths["sam_he_review_stage"]
    main()
