"""Reopen the mounted SAM publication and verify typing before participant selection."""
import json

import numpy as np
import pandas as pd

from atpase.config import settings, study_path
from atpase.images import image_id, read_level, read_mask
from atpase.sam_analysis import folder, inventory
from atpase.sam_publication import finish
from atpase.storage import verify_links
from hierarchical_bayes.cohort import read_analysis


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


def main():
    root = study_path("cellpose_analysis")
    if not (root / "reviewed" / "verification.json").is_file():
        raise ValueError("Expected the mounted visual review publication for both stains")
    crops = inventory()
    finish(root, crops, "verify")
    verify_typing_grid(root, crops)
    analysis = read_analysis()
    if (set(analysis.coverage.person) != {"P1", "P2", "P3", "P10", "C1", "C2"}
            or len(analysis.fibers) != 90331 or len(analysis.coverage) != 11):
        raise ValueError("Selected SAM cohort differs from the verified study inventory")
    verify_links(analysis.output / "report.html")
    print("Verified both SAM stains and reviews, 110,870 Fast Myo typing rows and the 90,331-fiber comparison.")


if __name__ == "__main__":
    main()
