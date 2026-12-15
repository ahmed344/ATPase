"""Screen small accepted H&E profiles on the registered stain pyramid."""

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from atpase.config import settings
from atpase.images import read_level
from atpase.measurement import REASONS


def appearance(rgb, labels, table, scales, cfg):
    """Measure the core and its immediate surroundings on the same pixel grid."""
    if rgb.shape[:2] != labels.shape:
        raise ValueError("H&E stain and label grids differ")
    radii = [max(1, round(cfg["ring_um"] / s)) for s in scales]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tuple(2*r+1 for r in radii))
    boxes = ndi.find_objects(labels)
    rows = []
    for label in table.loc[table.area_um2 <= cfg["max_area_um2"], "label"]:
        box = boxes[label-1] if label <= len(boxes) else None
        if box is None:
            continue
        ys, xs = box
        y = slice(max(0, ys.start-radii[1]), min(labels.shape[0], ys.stop+radii[1]))
        x = slice(max(0, xs.start-radii[0]), min(labels.shape[1], xs.stop+radii[0]))
        region = (labels[y, x] == label).astype(np.uint8)
        ring = cv2.dilate(region, kernel) > region
        core = cv2.erode(region, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if not ring.any() or core.sum() < 3:
            continue
        patch = rgb[y, x]
        inner = np.median(patch[core > 0], axis=0)
        outer = np.median(patch[ring], axis=0)
        rows.append((label, *inner, *outer))
    features = pd.DataFrame(rows, columns=["label", "r", "g", "b", "ring_r", "ring_g", "ring_b"])
    return features.merge(table[["label", "area_um2"]], on="label", validate="one_to_one")


def rejection_reasons(features, cfg):
    chroma = features.r - features.b
    red_drop = features.ring_r - features.r
    chroma_drop = features.ring_r - features.ring_b - chroma
    nuclear = ((features.r <= cfg["nuclear_max_red"]) & (chroma <= cfg["nuclear_max_red_minus_blue"])
               & (red_drop >= cfg["nuclear_min_red_drop"]) & (chroma_drop >= cfg["nuclear_min_chroma_drop"]))
    if "small_area_um2" in cfg:
        nuclear |= ((features.area_um2 < cfg["small_area_um2"]) & (features.r <= cfg["small_max_red"])
                    & (chroma <= cfg["nuclear_max_red_minus_blue"]) & (red_drop >= cfg["small_min_red_drop"])
                    & (chroma_drop >= cfg["small_min_chroma_drop"]))
    debris = ((features.ring_g >= cfg["debris_min_ring_green"]) & (features.g >= cfg["debris_min_green"])
              & (chroma <= cfg["debris_max_red_minus_blue"]) & (red_drop >= cfg["debris_min_red_drop"]))
    rejected = features.loc[nuclear | debris, ["label"]].astype({"label": int}).copy()
    rejected["reason"] = np.where(nuclear[nuclear | debris], REASONS[13], REASONS[14])
    return rejected


def screen_section(path, mask, table, cfg=None):
    if cfg is None:
        cfg = settings("he_cleanup")
    if table.empty:
        return pd.DataFrame({'label': pd.Series(dtype=int), 'reason': pd.Series(dtype=str)})
    rgb, scales, (rx, ry) = read_level(path, cfg["level"])
    features = appearance(rgb, mask[::ry, ::rx], table, scales, cfg)
    return rejection_reasons(features, cfg)


def filter_section(path, mask, excluded, table, reasons):
    """Transfer only rejected labels, preserving the existing geometry and IDs."""
    rejected = screen_section(path, mask, table)
    if rejected.empty:
        return table, reasons
    remove = np.zeros(int(table.label.max()) + 1, bool)
    remove[rejected.label] = True
    for y in range(0, len(mask), 256):
        block = mask[y:y+256]
        selected = remove[block]
        excluded[y:y+256][selected] = block[selected]
        block[selected] = 0
    return (table.loc[~table.label.isin(rejected.label)],
            pd.concat([reasons, rejected], ignore_index=True).sort_values("label"))
