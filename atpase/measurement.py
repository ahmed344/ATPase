"""Measure calibrated profiles, assign exclusions and transfer reviewed decisions."""
import math

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from atpase.config import settings
from atpase.segmentation import ellipse


REASONS = {1: "crop edge", 2: "insufficient resolved area", 3: "elongated",
           4: "irregular or disrupted outline", 5: "weak boundary evidence",
           6: "heterogeneous non-fiber or merged profile", 7: "faint background or debris",
           12: "outer tissue layer"}
REVIEW_REASONS = {8: "merged profiles on visual review", 9: "fold or disrupted tissue on visual review",
                  10: "longitudinal profile on visual review", 11: "non-muscle tissue on visual review",
                  13: "incomplete or mistraced outline on visual review"}
FIBER_COLUMNS = ["image_id", "label", "centroid_x_level0_px", "centroid_y_level0_px",
                 "area_um2", "min_feret_um", "interior_green_median", "admitted_by_dark_rule"]


def physical_geometry(region, sx, sy):
    """Pixel-footprint convex hull and true minimum support-line width in physical units."""
    contour = max(cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                  key=cv2.contourArea)
    centers = cv2.convexHull(contour).reshape(-1, 2)
    corners = centers[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    hull = cv2.convexHull((corners.reshape(-1, 2) * [sx, sy]).astype(np.float32)).reshape(-1, 2)
    edges = np.roll(hull, -1, axis=0) - hull
    normals = edges[:, ::-1] * [-1, 1] / np.linalg.norm(edges, axis=1)[:, None]
    widths = np.ptp(hull @ normals.T, axis=0)
    return float(widths.min()), cv2.contourArea(hull), hull


def tissue_envelope(tissue, green, pitch, closing_um=None):
    """Join narrow septa in the sampled fiber support and stained tissue."""
    cfg = settings("measurement")
    if closing_um is None:
        closing_um = cfg["envelope_closing_um"]
    radius = max(1, round(closing_um / pitch))
    support = tissue
    if green is not None:
        # Pale connective tissue belongs to the specimen envelope even when
        # it contains no fiber candidates. Estimate glass color at the crop border.
        border = np.concatenate((green[0], green[-1], green[:,0], green[:,-1]))
        glass = float(np.percentile(border, cfg["glass_percentile"]))
        stain = (green < glass-cfg["glass_contrast"]).astype(np.uint8)
        stain = cv2.morphologyEx(stain, cv2.MORPH_OPEN, ellipse(max(1, round(cfg["glass_opening_um"]/pitch))))
        support = tissue | stain
    return cv2.morphologyEx(support, cv2.MORPH_CLOSE, ellipse(radius))


def outer_layer(labels, plausible, scales, rgb=None, closing_um=None):
    """Find profiles facing external fragment contours, without peeling a second layer."""
    step = max(1, round(settings("measurement")["envelope_sample_um"] / math.sqrt(np.prod(scales))))
    sampled = labels[::step, ::step]
    tissue = plausible[sampled].astype(np.uint8)
    if not tissue.any():
        return np.empty(0, dtype=np.int32)
    green = rgb[::step, ::step, 1] if rgb is not None else None
    envelope = tissue_envelope(tissue, green, step * math.sqrt(np.prod(scales)), closing_um)
    contours, _ = cv2.findContours(envelope, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    _, fragments = cv2.connectedComponents(envelope)
    boxes = ndi.find_objects(fragments)
    edge_ids = set()
    for contour in contours:
        x, y = contour[:,0].T
        fragment = fragments[y[0],x[0]]
        box = boxes[fragment-1]
        seed = (fragments[box] == fragment) & (tissue[box] > 0)
        if not seed.any():
            continue
        # Assign an exterior contour only to profiles in its own fragment.
        nearest = ndi.distance_transform_edt(~seed, sampling=scales[::-1],
                                             return_distances=False, return_indices=True)
        yy, xx = nearest[:, y-box[0].start, x-box[1].start]
        edge_ids.update(np.unique(sampled[box][yy,xx]).tolist())
    return np.array(sorted(edge_ids), dtype=int)


def measure(labels, evidence, dark, scales, factors, ident, rgb=None, exclude_tissue_edge=None,
            *, min_solidity=None, closing_um=None):
    cfg = settings("measurement")
    min_solidity = cfg["min_solidity"] if min_solidity is None else min_solidity
    if exclude_tissue_edge is None:
        exclude_tissue_edge = cfg["exclude_tissue_edge"]
    sx, sy = scales
    h, w = labels.shape
    slices = ndi.find_objects(labels)
    keep = np.zeros(len(slices) + 1, np.uint32)
    rejected = np.zeros(len(slices) + 1, np.uint8)
    centers = np.full(len(keep), np.nan)
    relaxed_rim = np.zeros(len(keep), dtype=bool)
    plausible = np.zeros(len(keep), dtype=bool)
    geometry = {}
    inner_kernel = ellipse(max(1,round(cfg["interior_um"] / math.sqrt(sx*sy))))
    if rgb is not None:
        # Compare staining within the profile, suppressing scanner grain and its bright rim.
        rgb = cv2.GaussianBlur(rgb, (0, 0), cfg["smoothing_um"] / math.sqrt(sx*sy))
        bright_rim = cv2.dilate(rgb[:,:,1],ellipse(max(1, round(cfg["bright_rim_um"] / math.sqrt(sx*sy)))))
    for index, box in enumerate(slices, 1):
        if box is None:
            continue
        ys, xs = box
        region = (labels[box] == index).astype(np.uint8)
        size = cv2.countNonZero(region)
        area = size * sx * sy
        if ys.start == 0 or xs.start == 0 or ys.stop == h or xs.stop == w:
            rejected[index] = 1
            plausible[index] = area >= cfg["min_area_um2"]
            continue
        if area < cfg["min_area_um2"]:
            rejected[index] = 2
            continue
        feret, hull_area, hull = physical_geometry(region, sx, sy)
        moment = cv2.moments(region, binaryImage=True)
        _, sides, _ = cv2.minAreaRect(hull)
        aspect = max(sides) / max(min(sides), 1e-6)
        boundary = region - cv2.erode(region, np.ones((3, 3), np.uint8),
                                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
        coverage = cv2.mean(evidence[box], mask=boundary)[0]
        dark_fraction = cv2.mean(dark[box], mask=region)[0]
        faint = weak_rim = False
        heterogeneous = dark_fraction > cfg["dark_fraction"]
        if rgb is not None:
            interior = cv2.erode(region,inner_kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
            if not interior.any():
                interior = region
            mean, sd = cv2.meanStdDev(rgb[box],mask=interior)
            center = np.median(rgb[box][:,:,1][interior.astype(bool)])
            centers[index] = center
            rim_difference = bright_rim[box][boundary.astype(bool)] - float(center)
            median_rim = np.median(rim_difference)
            bright_fraction = np.mean(rim_difference > cfg["rim_pixel_contrast"])
            # A bright, continuous perimeter can surround a uniformly dark, small fiber.
            clear_rim = median_rim >= cfg["clear_rim"][0] and bright_fraction >= cfg["clear_rim"][1] and sd[1,0] < cfg["rim_max_sd"]
            relaxed_rim[index] = median_rim >= cfg["relaxed_rim"][0] and bright_fraction >= cfg["relaxed_rim"][1] and sd[1,0] < cfg["rim_max_sd"]
            weak_rim = median_rim < cfg["weak_rim"][0] and bright_fraction < cfg["weak_rim"][1] and area/hull_area < cfg["weak_rim"][2]
            faint = mean[1,0] > cfg["faint_green"] and mean[0,0]-mean[1,0] < cfg["faint_red_green"]
            dark_fraction = cv2.mean(dark[box],mask=interior)[0]
            heterogeneous = (sd[1,0] > cfg["texture_sd"][0] or (sd[1,0] > cfg["texture_sd"][1] and dark_fraction > cfg["texture_fraction"])
                             or (dark_fraction > cfg["dark_fraction"] and sd[1,0] > cfg["texture_sd"][2])) and not clear_rim
        if aspect > cfg["max_aspect"]:
            reason = 3
        elif area / hull_area < min_solidity:
            reason = 4
        elif coverage < cfg["min_coverage"] or weak_rim:
            reason = 5
        elif heterogeneous:
            reason = 6
        elif faint:
            reason = 7
        else:
            reason = 0
        rejected[index] = reason
        plausible[index] = reason in (0, 5, 6)
        if reason and not (reason == 6 and relaxed_rim[index] and not faint):
            continue
        x = (xs.start + moment["m10"]/size + 0.5) * factors[0]
        y = (ys.start + moment["m01"]/size + 0.5) * factors[1]
        geometry[index] = (x, y, area, feret)
    cutoff = float(np.nanquantile(centers, cfg["dark_quantile"])) if np.isfinite(centers).any() else np.nan
    rescued = (rejected == 6) & relaxed_rim & (centers <= cutoff)
    fibers = []
    if exclude_tissue_edge:
        edge_ids = outer_layer(labels, plausible, scales, rgb, closing_um)
        eligible = np.fromiter(geometry, dtype=int)
        edge_ids = np.intersect1d(edge_ids, eligible[(rejected[eligible] == 0) | rescued[eligible]])
        rejected[edge_ids] = 12
    for index, values in geometry.items():
        if rejected[index] == 6 and rescued[index]:
            rejected[index] = 0
        if rejected[index]:
            continue
        label = len(fibers) + 1
        keep[index] = label
        fibers.append((ident, label, *values, centers[index], bool(rescued[index])))
    counts = {name: int((rejected == i).sum()) for i, name in REASONS.items()}
    table = pd.DataFrame(fibers, columns=FIBER_COLUMNS)
    table.attrs["dark_cutoff"] = cutoff if np.isfinite(cutoff) else None
    return keep[labels], rejected[labels], table, counts


def recover_reviewed_outlines(rgb, old, baseline, mask, excluded, candidates, scales, factors,
                              *, source='retained reviewed outline', recovery_solidity=0., recovery_contrast=None,
                              confirm_outline=None):
    """Retain an unclaimed reviewed outline when its bright rim is still traceable."""
    cfg = settings("measurement")
    review = settings("review")
    if recovery_contrast is None:
        recovery_contrast = review["recovery_min_contrast"]
    candidates = candidates.copy()
    if 'outline_source' not in candidates:
        candidates['outline_source'] = 'revised watershed'
    occupied = np.bincount(old[mask > 0], minlength=len(baseline)+1)
    outer = np.bincount(old[excluded == 12], minlength=len(baseline)+1)
    pitch = np.sqrt(np.prod(scales))
    green = cv2.GaussianBlur(rgb[:, :, 1], (0, 0), cfg["smoothing_um"] / pitch)
    rim = cv2.dilate(green, ellipse(max(1, round(cfg["bright_rim_um"] / pitch))))
    kernel = ellipse(max(1, round(cfg["interior_um"] / pitch)))
    boxes = ndi.find_objects(old)
    restored = []
    for row in baseline.itertuples(index=False):
        old_size = row.area_um2 / np.prod(scales)
        if occupied[row.label] > review["recovery_max_occupied"]*old_size or outer[row.label] > review["recovery_max_occupied"]*old_size:
            continue
        box = boxes[row.label-1]
        region = (old[box] == row.label).astype(np.uint8)
        core = cv2.erode(region, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if not core.any():
            continue
        border = region - cv2.erode(region, np.ones((3,3),np.uint8),
                                    borderType=cv2.BORDER_CONSTANT, borderValue=0)
        contrast = rim[box][border>0].astype(float) - row.interior_green_median
        if np.median(contrast) < recovery_contrast or np.mean(contrast > cfg["rim_pixel_contrast"]) < review["recovery_rim_fraction"]:
            continue
        if recovery_solidity:
            _,hull_area,_=physical_geometry(region,*scales)
            if cv2.countNonZero(region)*np.prod(scales)/hull_area < recovery_solidity:
                continue
        new_id = len(candidates) + len(restored) + 1
        record = row._asdict()
        if occupied[row.label] or outer[row.label]:
            region &= (mask[box] == 0) & (excluded[box] != 12)
            n, _ = cv2.connectedComponents(region,connectivity=4)
            if n != 2:
                continue
            yy,xx = np.nonzero(region)
            interior = cv2.erode(region,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
            if not interior.any():
                continue
            record.update(centroid_x_level0_px=(box[1].start+xx.mean()+.5)*factors[0],
                          centroid_y_level0_px=(box[0].start+yy.mean()+.5)*factors[1],
                          area_um2=len(xx)*np.prod(scales), min_feret_um=physical_geometry(region,*scales)[0],
                          interior_green_median=float(np.median(green[box][interior>0])))
        if confirm_outline is not None and not confirm_outline(box,region):
            continue
        mask[box][region>0] = new_id
        excluded[box][region>0] = 0
        record.update(label=new_id, outline_source=source)
        restored.append(record)
    if restored:
        candidates = pd.concat([candidates,pd.DataFrame(restored)],ignore_index=True)
    return mask, excluded, candidates


def apply_decisions(mask, excluded, table, decisions, *, allowed_codes=REVIEW_REASONS):
    """Manual decisions refer to current automatic geometry, before renumbering."""
    table = table.copy()
    table['automatic_label'] = table.label
    if decisions.empty:
        return mask, excluded, table
    by_id = table.set_index('label')
    if decisions.label.duplicated().any() or not decisions.label.isin(by_id.index).all():
        raise ValueError('Review refers to a duplicate or missing candidate')
    geometry = ['centroid_x_level0_px', 'centroid_y_level0_px', 'area_um2', 'min_feret_um']
    if not np.allclose(by_id.loc[decisions.label, geometry], decisions[geometry], rtol=0, atol=1e-6):
        raise ValueError('Pilot candidate geometry differs from the review')
    if not decisions.exclusion_code.isin(allowed_codes).all():
        raise ValueError('Unknown exclusion code')
    codes = np.zeros(len(table)+1, np.uint8)
    codes[decisions.label] = decisions.exclusion_code
    table = table.loc[codes[table.label] == 0].copy()
    keep = np.zeros(len(codes), np.uint32)
    table['label'] = np.arange(1,len(table)+1)
    keep[table.automatic_label] = table.label
    return keep[mask], np.maximum(excluded,codes[mask]), table.reset_index(drop=True)
