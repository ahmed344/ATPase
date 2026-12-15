"""Verify automatic labels, calibration, projected previews and calibrated measurements."""

import json

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from atpase.images import outlined, read_level, read_mask, spec
from atpase.sam import verify_mask
from atpase.storage import digest
from atpase.config import settings
from atpase.measurement import REASONS
from atpase.sam_analysis import check_files, folder, frozen_record, matches_signature, signature
from atpase.sam_panels import PANEL_FILES


def verify_preview(path, panels, meta, mask, excluded):
    level = settings("sam_publication")["display_level"]
    rgb, _, stride = read_level(path, level)
    if meta["display_stride_xy"] != stride:
        raise ValueError(f"Display stride differs: {panels}")
    h, w = rgb.shape[:2]
    with Image.open(panels / "overview_full.jpg") as im:
        if im.size != (max(800, w), h + 62) or list(im.size) != meta["preview_size_wh"]:
            raise ValueError(f"Full preview dimensions differ: {panels}")
        decoded = np.asarray(im)[62:, :w]
    rx, ry = stride
    labels = mask[::ry, ::rx]
    rejected = excluded[::ry, ::rx]
    expected = outlined(rgb, labels, rejected)
    # Check stain, accepted edges and excluded edges independently of the JPEG encoder.
    # Omit annotated fields (white box and number). Keep all other image regions.
    sample = np.ones((h, w), bool)
    for x, y, width, height in meta["windows_xywh_level0"]:
        sample[max(0, y//ry-2):min(h, (y+height)//ry+3),
               max(0, x//rx-2):min(w, (x+width)//rx+3)] = False
    errors = abs(expected[::3, ::3].astype(np.int16) - decoded[::3, ::3]).max(axis=2)
    sampled = expected[::3, ::3]
    for color in ([15, 235, 206], [255, 168, 30], None):
        test = sample[::3, ::3]
        if color is not None:
            test = test & (sampled == color).all(axis=2)
        if test.any() and np.mean(errors[test] > 45) > 0.02:
            raise ValueError(f"Native overlay or stain alignment differs: {panels}")


def verify_batch(root, crops):
    inventory = []
    tables = []
    for stain, path in crops:
        dest = folder(root, stain, path)
        auto = json.loads((dest / "section.json").read_text())
        inputs = signature(stain, path, frozen_record(stain))
        if not matches_signature(auto["signature"], inputs, "eligibility"):
            raise ValueError(f"Source or inference settings differ: {dest}")
        check_files(dest, auto)
        table = pd.read_csv(dest / "measurements.csv", float_precision="round_trip")
        for key in ("stain", "specimen", "group", "image_id"):
            if not table[key].eq(inputs[key]).all():
                raise ValueError(f"Section {key} mismatch: {dest}")
        if len(table) != auto["n_fibers"] or (table.area_um2 < inputs["eligibility"]["min_area_um2"]).any():
            raise ValueError(f"Automatic count or area cutoff mismatch: {dest}")
        mask = verify_mask(dest / "fibers.ome.tif", path, table.astype({"label": int, "area_um2": float,
                           "min_feret_um": float, "centroid_x_level0_px": float, "centroid_y_level0_px": float}))
        if spec(dest / "excluded.ome.tif") != spec(path):
            raise ValueError(f"Exclusion mask geometry differs: {dest}")
        excluded = read_mask(dest / "excluded.ome.tif")
        reasons = pd.read_csv(dest / "exclusions.csv")
        rejected_ids = [k for k, box in enumerate(ndi.find_objects(excluded), 1) if box is not None]
        np.testing.assert_array_equal(rejected_ids, reasons.label)
        if (len(reasons) != auto["n_excluded"] or not reasons.reason.isin(REASONS.values()).all()
                or reasons.label.isin(table.label).any()):
            raise ValueError(f"Invalid exclusion records: {dest}")
        for y in range(0, len(mask), 512):
            if np.any((mask[y:y+512] > 0) & (excluded[y:y+512] > 0)):
                raise ValueError(f"Accepted and excluded masks overlap: {dest}")
        panels = dest / "panels"
        meta = json.loads((panels / "panels.json").read_text())
        if (not matches_signature(meta["signature"], {"automatic": auto["sha256"],
                                  "level": settings("sam_publication")["display_level"],
                                  "review": settings("review")}, "review")
                or any(digest(panels / k) != meta["sha256"][k] for k in PANEL_FILES)):
            raise ValueError(f"Review panels differ from their checkpoint: {dest}")
        verify_preview(path, panels, meta, mask, excluded)
        del excluded, mask
        inventory.append({"stain": stain, "specimen": inputs["specimen"], "group": inputs["group"],
                          "image_id": dest.name, "automatic": len(table), "automatic_exclusions": len(reasons),
                          "preview_width_px": meta["preview_size_wh"][0],
                          "preview_height_px": meta["preview_size_wh"][1]})
        tables.append(table.astype({"label": int, "area_um2": float, "min_feret_um": float,
                                    "centroid_x_level0_px": float, "centroid_y_level0_px": float}))
        print(f"Verified {stain} {dest.name}", flush=True)
    inventory = pd.DataFrame(inventory)
    return pd.concat(tables, ignore_index=True), inventory


def verify_automatic(root, crops):
    from atpase.config import pool_config
    if settings("runtime")["jobs"] > 1:
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial
        with ProcessPoolExecutor(max_workers=min(3,settings("runtime")["jobs"]), **pool_config()) as pool:
            batches = list(pool.map(partial(verify_batch,root), ([crop] for crop in crops)))
        fibers, inventory = [pd.concat(parts,ignore_index=True) for parts in zip(*batches)]
    else:
        fibers, inventory = verify_batch(root,crops)
    if inventory.groupby("stain").automatic.sum().to_dict() != settings("sam_publication")["reference_fibers"]:
        raise ValueError("Verified automatic fiber totals differ from the study inventory")
    return fibers, inventory
