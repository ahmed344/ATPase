"""Match previously excluded fiber candidates to revised masks in the same section."""


import math

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from atpase.config import settings
from atpase.measurement import REVIEW_REASONS, measure
from atpase.segmentation import segment
from atpase.figures import inner_edges

GEOMETRY = ["centroid_x_level0_px", "centroid_y_level0_px", "area_um2", "min_feret_um"]
MATCH_COLUMNS = ["prior_label", "prior_code", "label", "prior_coverage", "new_coverage", "iou"]


def reviewed_region(row, cutout, x, y, scales, factors):
    """Use both the old area and centroid. The centroid can fall outside a concave outline."""
    _, components, stats, centers = cv2.connectedComponentsWithStats(
        (cutout == row.exclusion_code).astype(np.uint8), connectivity=8)
    expected = np.array([row.centroid_x_level0_px, row.centroid_y_level0_px]) / factors
    area_matches = np.isclose(stats[1:, cv2.CC_STAT_AREA] * np.prod(scales), row.area_um2,
                              rtol=0, atol=1e-6)
    center_matches = np.all(np.abs(centers[1:] + [x+.5, y+.5] - expected) < 1e-5, axis=1)
    ids = np.flatnonzero(area_matches & center_matches)
    if len(ids) == 1:
        return components == ids[0] + 1
    return None


def match_exclusions(prior, rgb, old_excluded, mask, candidates, scales, factors, ident):
    areas = candidates.set_index("label").area_um2 / np.prod(scales)
    original_automatic = None
    records = []
    for row in prior[prior.exclusion_code > 0].itertuples():
        cx, cy = np.array([row.centroid_x_level0_px, row.centroid_y_level0_px]) / factors
        radius = math.ceil(settings("review")["match_radius_scale"] * np.sqrt(row.area_um2 / np.prod(scales))) + settings("review")["match_padding_px"]
        x, y = max(0, int(cx)-radius), max(0, int(cy)-radius)
        box = np.s_[y:int(cy)+radius+1, x:int(cx)+radius+1]
        previous = reviewed_region(row, old_excluded[box], x, y, scales, factors)
        if previous is None:
            # Touching exclusions with the same reason share a value in the saved mask.
            # Reconstruct the old automatic ID and verify geometry before using it.
            if original_automatic is None:
                labels, evidence, dark = segment(rgb, scales)
                original_automatic, _, original_table, _ = measure(labels, evidence, dark,
                                                                    scales, factors, ident, rgb)
                del labels, evidence, dark
                original_table = original_table.set_index("label")
            if not np.allclose(original_table.loc[row.label, GEOMETRY].to_numpy(float),
                               [getattr(row, k) for k in GEOMETRY], rtol=0, atol=1e-6):
                raise ValueError(f"{ident}: original geometry mismatch for {row.label}")
            previous = original_automatic[box] == row.label
            if (not np.isclose(previous.sum()*np.prod(scales),row.area_um2,rtol=0,atol=1e-6)
                    or not np.all(old_excluded[box][previous] == row.exclusion_code)):
                raise ValueError(f"{ident}: saved exclusion differs for {row.label}")
        old_size = previous.sum()
        labels, counts = np.unique(mask[box][previous], return_counts=True)
        found = False
        for label, count in zip(labels, counts):
            if not label:
                continue
            new_size = areas.at[label]
            old_fraction, new_fraction = count / old_size, count / new_size
            if max(old_fraction, new_fraction) < settings("review")["overlap_fraction"]:
                continue
            iou = count / (old_size + new_size - count)
            records.append((row.label, row.exclusion_code, label, old_fraction, new_fraction, iou))
            found = True
        if not found:
            records.append((row.label, row.exclusion_code, 0, 0., 0., 0.))
    return pd.DataFrame(records, columns=MATCH_COLUMNS)


def review_candidates(matches, candidates):
    overlaps = matches[matches.label > 0].sort_values("iou", ascending=False)
    strongest = overlaps.drop_duplicates("label").set_index("label")
    result = candidates.set_index("label")[GEOMETRY].join(strongest, how="inner").sort_index()
    result["carry_exclusion"] = result.iou >= settings("review")["carry_iou"]
    return result.reset_index()


def candidate_panels(rgb, mask, old_excluded, candidates, dest):
    """Compare the original stain, former exclusions (gold), and new object (cyan)."""
    boxes = ndi.find_objects(mask)
    side, header = 108, 24
    for start in range(0, len(candidates), 15):
        group = candidates.iloc[start:start+15]
        sheet = Image.new("RGB", (9*side, (side+header)*math.ceil(len(group)/3)), "white")
        draw = ImageDraw.Draw(sheet)
        for j,row in enumerate(group.itertuples()):
            yy,xx = boxes[row.label-1]
            pad = max(8, round(.18*max(yy.stop-yy.start,xx.stop-xx.start)))
            box = np.s_[max(0,yy.start-pad):yy.stop+pad, max(0,xx.start-pad):xx.stop+pad]
            raw = rgb[box]
            before, after = raw.copy(), raw.copy()
            before[inner_edges(np.where(np.isin(old_excluded[box],list(REVIEW_REASONS)),old_excluded[box],0))] = (255,195,30)
            after[inner_edges(mask[box] == row.label)] = (0,234,217)
            x, y = j%3*3*side, j//3*(side+header)
            draw.text((x+3,y+3), f'ID {row.label}   prior {row.prior_code}   IoU {row.iou:.2f}', fill="black")
            for col,array in enumerate((raw,before,after)):
                im = Image.fromarray(array)
                scale = side / max(im.size)
                im = im.resize((max(1,round(im.width*scale)), max(1,round(im.height*scale))),
                               Image.Resampling.BILINEAR)
                sheet.paste(im,(x+col*side+(side-im.width)//2,y+header+(side-im.height)//2))
        sheet.save(dest/f"candidates_{start//15+1:02d}.jpg",quality=95,subsampling=0)
