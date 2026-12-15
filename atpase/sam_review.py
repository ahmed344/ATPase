"""Replay signed visual decisions without changing the automatic label space."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from atpase.images import read_mask, save_mask
from atpase.sam import verify_mask
from atpase.storage import digest, write_json
from atpase.sam_analysis import folder


def notes_path(root, stain, path):
    dest = folder(root, stain, path)
    return root / "reviewed" / "inputs" / dest.parent.name / (dest.name + ".json")


def adjudicate(auto, note, targets, meta, table):
    if (note["mask_sha256"] != auto["sha256"]["fibers.ome.tif"]
            or note["image_id"] != auto["signature"]["image_id"] or note["stain"] != auto["signature"]["stain"]):
        raise ValueError("Visual decisions refer to a different automatic mask")
    if (len(note["field_notes"]) != len(meta["windows_xywh_level0"])
            or not all(isinstance(s, str) and s.strip() for s in
                       [*note["field_notes"], note["largest_notes"], note["smallest_notes"], note["reviewer"]])
            or note["other_reviewed_decision"] != "keep"):
        raise ValueError("Incomplete field or candidate review")
    targets = targets.copy()
    exclusions = {int(k): reason for k, reason in note["exclude"].items()}
    if not set(exclusions).issubset(targets.label) or not all(exclusions.values()):
        raise ValueError("Exclusion refers to an uninspected label or lacks a reason")
    original = table.set_index("label", verify_integrity=True)
    selected = targets.set_index("label", verify_integrity=True)
    pd.testing.assert_frame_equal(original.loc[selected.index], selected[original.columns],
                                  check_dtype=False, atol=1e-8, rtol=0)
    targets["decision"] = ["exclude" if k in exclusions else "keep" for k in targets.label]
    targets["reason"] = [exclusions.get(k, "Retained on visual inspection") for k in targets.label]
    targets["automatic_mask_sha256"] = note["mask_sha256"]
    return targets, table[~table.label.isin(exclusions)].copy()


def review_section(root, stain, path, *, verify_only):
    src = folder(root, stain, path)
    dest = folder(root / "reviewed", stain, path)
    panels = src / "panels"
    inputs = notes_path(root, stain, path)
    note = json.loads(inputs.read_text())
    auto = json.loads((src / "section.json").read_text())
    if note["panels_sha256"] != digest(panels / "panels.json"):
        raise ValueError(f"Visual decisions refer to different panels: {src}")
    table = pd.read_csv(src / "measurements.csv")
    decisions, kept = adjudicate(auto, note, pd.read_csv(panels / "review_targets.csv"),
                                 json.loads((panels / "panels.json").read_text()), table)
    marker = dest / "review.json"
    stamp = {"notes_sha256": digest(inputs), "automatic_sha256": auto["sha256"]}
    current = marker.is_file() and json.loads(marker.read_text())["inputs"] == stamp
    names = ("fibers.ome.tif", "measurements.csv", "decisions.csv")
    if not verify_only and not current:
        dest.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            stage = Path(temp)
            mask = read_mask(src / names[0])
            erase = decisions.loc[decisions.decision.eq("exclude"), "label"]
            lut = np.arange(int(mask.max()) + 1, dtype=mask.dtype)
            lut[erase.to_numpy(dtype=int)] = 0
            for y in range(0, len(mask), 512):
                mask[y:y+512] = lut[mask[y:y+512]]
            save_mask(stage / names[0], mask, auto["signature"]["pixel_size_xy_um"])
            del mask
            kept.to_csv(stage / names[1], index=False)
            decisions.to_csv(stage / names[2], index=False)
            write_json(stage / marker.name, {"inputs": stamp, "sha256": {k: digest(stage / k) for k in names}})
            for name in (*names, marker.name):
                (stage / name).replace(dest / name)
    saved = json.loads(marker.read_text())
    if saved["inputs"] != stamp or any(digest(dest / k) != saved["sha256"][k] for k in names):
        raise ValueError(f"Reviewed checkpoint differs: {dest}")
    pd.testing.assert_frame_equal(pd.read_csv(dest / names[1]), kept.reset_index(drop=True), check_dtype=not kept.empty)
    pd.testing.assert_frame_equal(pd.read_csv(dest / names[2]), decisions, check_dtype=not decisions.empty)
    reviewed = verify_mask(dest / names[0], path, kept.astype({"label": int, "area_um2": float,
                           "min_feret_um": float, "centroid_x_level0_px": float, "centroid_y_level0_px": float}))
    # Geometry alone cannot distinguish every possible outline with the same measurements.
    original = read_mask(src / names[0])
    lut = np.zeros(int(original.max()) + 1, dtype=original.dtype)
    ids = kept.label.to_numpy(dtype=int)
    lut[ids] = ids
    for y in range(0, len(original), 512):
        np.testing.assert_array_equal(reviewed[y:y+512], lut[original[y:y+512]])
    return kept, decisions, note
